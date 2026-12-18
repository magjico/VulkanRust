use anyhow::Result;

use winit::window::Window;

use vulkanalia::prelude::v1_0::*;

use crate::math::Vec3;
use crate::gpu::{
	GraphicsPipelineBuilder,
	Pipeline,
    GPUContext,
};
use crate::render::{
	BRDFLut,
	ColorAttachment,
	CommandRecorder,
	Cubemap,
	DepthAttachment,
	DescriptorLayouts,
	Descriptors,
	PushConstants,
	Swapchain,
	TextureData,
	TexturesStorage,
	IBLMaps,
	create_texture_sampler,
	create_ibl_sampler,
	generate_environment,
	generate_irradiance,
	generate_lut,
	generate_prefiltered,
};
use crate::resources::{
	FrameSync,
	GeometryBuffer,
	SetupCommand,
	UniformBuffers,
	full_mip_count,
};
use crate::scene::{
	Time,
	Camera,
	CameraBuilder,
	ECSContext,
	LightBuffer,
	ModelsStorage,
	ModelRegistry,
};
use crate::constants::{
	VERT,
	FRAG,
	SKYBOX_VERT,
	SKYBOX_FRAG,
	MAX_FRAMES_IN_FLIGHT,
	ENV_CUBEMAP_SIZE,
	IRRADIANCE_SIZE,
	PREFILTERED_SIZE,
};
use crate::setup::{
	load_gltf_models,
	create_default_texture,
	create_default_lighting,
	spawn_from_cesium_man_instances,
	spawn_from_brain_stem_instance,
	load_alps_environment,
};

/// Resources whose lifetime is tied to the swapchain.
///
/// All of these depend on the swapchain extent, format or image count, and are
/// therefore destroyed and rebuilt whenever the window is resized.
///
/// ## Fields
///
/// - `swapchain` ( [Swapchain] ) - Presentation images and their views.
/// - `color_attachment` ( [ColorAttachment] ) - Multisampled color target, resolved into the swapchain image at the end of the pass.
/// - `depth_attachment` ( [DepthAttachment] ) - Depth target, sized to the swapchain extent.
#[derive(Debug)]
pub struct SwapchainDependant {
	pub swapchain:			Swapchain,
	pub color_attachment:	ColorAttachment,
	pub depth_attachment:	DepthAttachment,
}

impl SwapchainDependant {
	pub fn new(
		window:		&Window,
		instance:	&Instance,
		device:		&Device,
		gpu:		&mut GPUContext,
		surface:	vk::SurfaceKHR,
	) -> Result<Self> {
		let swapchain = Swapchain::new(
			window,
			instance,
			device,
			gpu.physical_device,
			surface,
			&mut gpu.queue_family_indices
		)?;

		let color_attachment = ColorAttachment::new(
			instance,
			device,
			gpu.physical_device,
			swapchain.vk_extent.width,
			swapchain.vk_extent.height,
			gpu.max_msaa_samples,
			swapchain.vk_format
		)?;

		let depth_attachment = DepthAttachment::new(
			instance,
			device,
			gpu.physical_device,
			swapchain.vk_extent.width,
			swapchain.vk_extent.height,
			gpu.max_msaa_samples
		)?;

		Ok(Self {
			swapchain,
			color_attachment,
			depth_attachment,
		})
	}

	/// ## Safety
	/// 
	/// The caller must ensure the device is idle.
	#[rustfmt::skip]
    #[allow(unsafe_op_in_unsafe_fn)]
	pub unsafe fn destroy(&self, device: &Device) {
        self.depth_attachment.destroy(device);
		self.color_attachment.destroy(device);
        self.swapchain.destroy(device);
	}

	/// Rebuilds the swapchain and its attachments after a window resize.
	///
	/// The previous resources are destroyed first, so the caller must have waited on
	/// device idle beforehand.
	#[rustfmt::skip]
	pub fn recreate(
		&mut self,
		window: 	&Window,
		device:		&Device,
		instance:	&Instance,
		surface:	vk::SurfaceKHR,
		gpu:		&mut GPUContext,
	) -> Result<()> {
		unsafe { self.destroy(device) };
		*self = Self::new(window, instance, device, gpu, surface)?;
		Ok(())
	}
}

/// Resources created once and kept for the whole run of the application.
///
/// None of these depend on the swapchain, so they survive window resizes.
///
/// ## Fields
///
/// - `gpu` ( [GPUContext] ) - Selected GPU, its queues and capabilities.
/// - `descriptor_layouts` ( [DescriptorLayouts] ) - Layouts of the four descriptor sets, also needed to build the pipeline layout.
/// - `descriptors` ( [Descriptors] ) - Descriptor pool and every set allocated from it.
/// - `graphic_pipeline` ( [Pipeline] ) - Graphics pipeline and its layout, baked against the swapchain format, the depth format and the sample count.
/// - `skybox_pipeline` ( [Pipeline] ) - Draws the environment as a background: a fullscreen triangle at the far plane, depth-tested but not depth-writing, so it only fills what the geometry left empty.
/// - `brdf_lut` ( [BRDFLut] ) - Pre-integrated split-sum BRDF. Scene-independent, so it is generated once and never rebuilt.
/// - `env_cubemap` ( [Cubemap] ) - The HDR panorama projected onto six faces. Sampled directly by the skybox, and convolved into the maps the IBL terms read.
/// - `irr_cubemap` ( [Cubemap] ) - Diffuse irradiance convolved from `env_cubemap`, read by the PBR shader for the indirect diffuse term.
/// - `uniform_buffers` ( [UniformBuffers] ) - One uniform buffer per swapchain image, so the count follows the image count.
/// - `command_recorder` ( [CommandRecorder] ) - Command pools, command buffers, and the per-frame scratch buffers used while recording.
/// - `geometry` ( [GeometryBuffer] ) - Vertices and indices of every loaded model, with the offsets locating each mesh.
/// - `textures` ( [TexturesStorage] ) - Every texture of every loaded model, indexed by ID.
/// - `default_texture` ( [TextureData] ) - Fallback bound wherever a material declares no texture.
/// - `camera` ( [Camera] ) - Active camera, source of the view and projection matrices.
/// - `light_buffer` ( [LightBuffer] ) - Scene lights, read by the fragment shader.
/// - `sync` ( [FrameSync] ) - Semaphores and fences ordering frames in flight.
#[derive(Debug)]
pub struct Persistent {
	pub gpu:						GPUContext,
	pub descriptor_layouts:			DescriptorLayouts,
	pub descriptors:				Descriptors,
	pub graphic_pipeline:			Pipeline,
	pub skybox_pipeline:			Pipeline,
	pub brdf_lut:					BRDFLut,
	pub env_cubemap:				Cubemap,
	pub irr_cubemap:				Cubemap,
	pub pre_cubemap:				Cubemap,
	pub uniform_buffers:			UniformBuffers,
	pub command_recorder:			CommandRecorder,
	pub geometry_buffer:			GeometryBuffer,
	pub textures:					TexturesStorage,
	pub texture_sampler:			vk::Sampler,
	pub ibl_sampler:				vk::Sampler,
	pub default_texture:			TextureData,
	pub camera:						Camera,
	pub light_buffer:				LightBuffer,
	pub sync:						FrameSync,
}

impl Persistent {
	pub fn new(
		instance: 				&Instance,
		device:					&Device,
		ecs_context:			&mut ECSContext,
		transient:				&SwapchainDependant,
		gpu:					GPUContext,
		descriptor_layouts:		DescriptorLayouts,
	) -> Result<Self> {
		let swapchain_images_count = transient.swapchain.vk_images.len();
		let push_constant_ranges = &PushConstants::get_ranges();

		let graphic_pipeline = GraphicsPipelineBuilder::new(
			&[
				(VERT, vk::ShaderStageFlags::VERTEX),
				(FRAG, vk::ShaderStageFlags::FRAGMENT),
			],
			descriptor_layouts.pbr_slice(),
			transient.swapchain.vk_format,
			transient.depth_attachment.vk_format
		)
			.samples(gpu.max_msaa_samples)
			.min_sample_shading(0.2)
			.alpha_blending_enabled(true)
			.push_constants(push_constant_ranges)
			.build(device)?;

		let skybox_pipeline = Pipeline::graphics_builder(
			&[
				(SKYBOX_VERT, vk::ShaderStageFlags::VERTEX),
				(SKYBOX_FRAG, vk::ShaderStageFlags::FRAGMENT),
			],
			&[descriptor_layouts.global(), descriptor_layouts.skybox()],
			transient.swapchain.vk_format,
			transient.depth_attachment.vk_format,
		)
			.samples(gpu.max_msaa_samples)
			.cull_mode(vk::CullModeFlags::NONE)
			.read_vertex_input(false)
			.depth_read_only()
			.build(device)?;

		let uniform_buffers = UniformBuffers::new(
            instance,
            device,
            gpu.physical_device,
            swapchain_images_count
        )?;

		let command_recorder = CommandRecorder::new(
			device,
			&gpu.queue_family_indices,
			swapchain_images_count
		)?;

		let mut setup = SetupCommand::new(
			device,
			gpu.queue_family_indices.get2(vk::QueueFlags::GRAPHICS)?
		)?;

		let mut models = ModelsStorage::new();
		let mut textures = TexturesStorage::new();
		let mut model_registry = ModelRegistry::new();

		load_gltf_models(
			device,
			instance,
			gpu.physical_device,
			&mut setup,
			&mut models,
			&mut textures,
			&mut model_registry
		)?;

		let texture_sampler = create_texture_sampler(device)?;
		let ibl_sampler = create_ibl_sampler(device)?;

		let default_texture = create_default_texture(
			instance,
			device,
			gpu.physical_device,
			&mut setup
		)?;

		let geometry_buffer = GeometryBuffer::new(
			instance,
			device,
			gpu.physical_device,
			&models,
			&mut setup,
		)?;

		let brdf_lut = BRDFLut::new(
			instance,
			device,
			gpu.physical_device
		)?;
		generate_lut(device, &mut setup, &brdf_lut)?;

		let sky_env = load_alps_environment()?;

		let env_cubemap = Cubemap::new(
			instance,
			device,
			gpu.physical_device,
			ENV_CUBEMAP_SIZE,
			full_mip_count(ENV_CUBEMAP_SIZE, ENV_CUBEMAP_SIZE),
		)?;
		generate_environment(
			instance,
			device,
			gpu.physical_device,
			&env_cubemap,
			&mut setup,
			&sky_env,
			texture_sampler
		)?;

		let irr_cubemap = Cubemap::new(
			instance,
			device,
			gpu.physical_device,
			IRRADIANCE_SIZE,
			1,
		)?;
		generate_irradiance(
			device,
			&env_cubemap,
			&irr_cubemap,
			&mut setup,
			texture_sampler
		)?;

		let pre_cubemap = Cubemap::new(
			instance,
			device,
			gpu.physical_device,
			PREFILTERED_SIZE,
			full_mip_count(PREFILTERED_SIZE, PREFILTERED_SIZE)
		)?;
		generate_prefiltered(
			device,
			&mut setup,
			&env_cubemap,
			&pre_cubemap,
			texture_sampler
		)?;

		setup.flush(device, gpu.graphics_queue)?;

		let light_buffer = create_default_lighting(
			instance,
			device,
			gpu.physical_device
		)?;

		let ibl_maps = IBLMaps {
			brdf_lut_view: brdf_lut.0.vk_image_view,
			irr_view: irr_cubemap.resource.vk_image_view,
			pre_view: pre_cubemap.resource.vk_image_view,
			sampler: ibl_sampler,
		};

		let descriptors = Descriptors::new(
			device,
			ecs_context,
			&descriptor_layouts,
			&uniform_buffers.vk_buffers,
			&textures,
			&default_texture,
			texture_sampler,
			&models,
			&light_buffer,
			env_cubemap.resource.vk_image_view,
			&ibl_maps,
			swapchain_images_count
		)?;

		let sync = FrameSync::new(
			device,
			MAX_FRAMES_IN_FLIGHT,
			swapchain_images_count
		)?;

		// TODO: support multiple cameras
        let mut camera = CameraBuilder::new()
            .position(Vec3::new(0.0,8.0, 4.0))
            .movement_speed(10.0)
            .mouse_sensitivity(0.02)
            .build();

        camera.look_at(Vec3::new(0.0, 0.0, 0.75), None);

		// update ecs_context + spawn entities
		ecs_context.world.insert_resource(models);
		ecs_context.world.insert_resource(Time(0.0));
		spawn_from_cesium_man_instances(&mut ecs_context.world, &model_registry)?;
        spawn_from_brain_stem_instance(&mut ecs_context.world, &model_registry)?;

		Ok(Self {
			gpu,
			descriptor_layouts,
			descriptors,
			graphic_pipeline,
			skybox_pipeline,
			brdf_lut,
			env_cubemap,
			irr_cubemap,
			pre_cubemap,
			uniform_buffers,
			command_recorder,
			geometry_buffer,
			textures,
			texture_sampler,
			ibl_sampler,
			default_texture,
			camera,
			light_buffer,
			sync,
		})
	}

	/// ## Safety
	/// 
	/// The caller must ensure the device is idle.
	#[rustfmt::skip]
    #[allow(unsafe_op_in_unsafe_fn)]
    pub unsafe fn destroy(&self, device: &Device) {
		self.uniform_buffers.destroy(device);
		self.graphic_pipeline.destroy(device);
		self.skybox_pipeline.destroy(device);
		self.env_cubemap.destroy(device);
		self.irr_cubemap.destroy(device);
		self.pre_cubemap.destroy(device);
		self.brdf_lut.destroy(device);
		self.textures.destroy(device);
		device.destroy_sampler(self.texture_sampler, None);
		device.destroy_sampler(self.ibl_sampler, None);
		self.default_texture.destroy(device);
		self.light_buffer.destroy(device);
		self.descriptors.destroy(device);
		self.descriptor_layouts.destroy(device);
		self.sync.destroy(device);
		self.geometry_buffer.destroy(device);
		self.command_recorder.destroy(device);
	}
}