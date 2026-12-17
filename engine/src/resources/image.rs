use anyhow::{Result, anyhow};

use vulkanalia::prelude::v1_0::*;

use crate::gpu::get_memory_type_index;

#[derive(Debug)]
pub struct ImageResource {
	pub vk_image: vk::Image,
	pub vk_image_memory: vk::DeviceMemory,
	pub vk_image_view: vk::ImageView,
}

impl ImageResource {
    /// ## Safety
    /// 
    /// The caller must ensure the device is idle.
	#[allow(unsafe_op_in_unsafe_fn)]
    pub unsafe fn destroy(&self, device: &Device) {
		device.destroy_image_view(self.vk_image_view, None);
        device.free_memory(self.vk_image_memory, None);
        device.destroy_image(self.vk_image, None);
	}
}

/// Builder for [vk::Image] creation, with the defaults most images use.
#[derive(Debug)]
pub struct ImageBuilder {
	extent:			vk::Extent3D,
    format:			vk::Format,
    usage:			vk::ImageUsageFlags,
    mip_levels:		u32,
    array_layers:	u32,
    samples:		vk::SampleCountFlags,
    tiling:			vk::ImageTiling,
    properties:		vk::MemoryPropertyFlags,
    flags:			vk::ImageCreateFlags,
}

impl ImageBuilder {
	pub fn new(
		extent: vk::Extent3D,
		format: vk::Format,
		usage: vk::ImageUsageFlags
	) -> Self {
		Self {
            extent,
            format,
            usage,
            mip_levels:		1,
            array_layers:	1,
            samples:		vk::SampleCountFlags::_1,
            tiling:			vk::ImageTiling::OPTIMAL,
            properties:		vk::MemoryPropertyFlags::DEVICE_LOCAL,
            flags:			vk::ImageCreateFlags::empty(),
        }
	}

	#[inline]
	pub fn mip_levels(mut self, mip_levels: u32) -> Self {
		self.mip_levels = mip_levels;
		self
	}

	#[inline]
	pub fn samples(mut self, samples: vk::SampleCountFlags) -> Self {
		self.samples = samples;
		self
	}

	#[inline]
	pub fn cube(mut self) -> Self {
		self.array_layers = 6;
		self.flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
		self
	}

	/// Build a [`vk::Image`] and its attached [`vk::DeviceMemory`].
	/// 
	/// ## Arguments
	/// 
	/// - `instance` (&[`Instance`]) - Vulkan instance.
	/// - `device` (&[`Device`]) - Vulkan device.
	/// - `physical_device` ([`vk::PhysicalDevice`]) - GPU.
	/// 
	/// ## Returns
	/// 
	/// - `Result<(vk::Image, vk::DeviceMemory)>`.
	/// 
	/// ## Examples
	/// 
	/// ```
	/// use crate::resources::create_image;
	/// 
	/// let (color_image, color_image_memory) = ImageBuilder::new()
	///     .build(
	///         instance,
	///         device,
	///         physical_device,
    ///     )?;
	/// ```
	pub fn build(
		self,
		instance: &Instance,
		device: &Device,
		physical_device: vk::PhysicalDevice,
	) -> Result<(vk::Image, vk::DeviceMemory)> {
		// TODO: manage the 1D texture case.
		let image_type = if self.extent.depth > 1 {
			vk::ImageType::_3D
		} else  {
			vk::ImageType::_2D
		};

		let info = vk::ImageCreateInfo::builder()
			.image_type(image_type)
			.extent(self.extent)
			.mip_levels(self.mip_levels)
			.array_layers(self.array_layers)
			.format(self.format)
			.tiling(self.tiling)
			.initial_layout(vk::ImageLayout::UNDEFINED)
			.usage(self.usage)
			.sharing_mode(vk::SharingMode::EXCLUSIVE)
			.samples(self.samples)
			.flags(self.flags);

		unsafe {
			let image = device.create_image(&info, None)?;
			let requirements = device.get_image_memory_requirements(image);

			let info = vk::MemoryAllocateInfo::builder()
				.allocation_size(requirements.size)
				.memory_type_index(get_memory_type_index(
					instance,
					physical_device,
					self.properties,
					requirements
				)?);
			
			let image_memory = device.allocate_memory(&info, None)?;
			device.bind_image_memory(image, image_memory, 0)?;
			Ok((image, image_memory))
		}
	}
}

/// Change an image layout state for GPU synchronization.
/// 
/// ## Arguments
/// 
/// - `device` (`&Device`) - Vulkan Device.
/// - `setup_command_buffer` ([`vk::CommandBuffer`]) - to record operation into.
/// - `image` ([`vk::Image`]) - source image.
/// - `old_layout` ([`vk::ImageLayout`]) - current source image layout.
/// - `new_layout` ([`vk::ImageLayout`]) - wanted source image layout.
/// - `mip_levels` (`u32`) - mip level of the image.
pub fn transition_image_layout(
	device: &Device,
	setup_command_buffer: vk::CommandBuffer,
	image: vk::Image,
	old_layout: vk::ImageLayout,
	new_layout: vk::ImageLayout,
    mip_levels: u32,
) -> Result<()> {
	// Transition barrier masks
	let (
		src_access_mask,
		dst_access_mask,
		src_stage_mask,
		dst_stage_mask,
	) = match (old_layout, new_layout) {
		(vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL) => (
			vk::AccessFlags::empty(),
			vk::AccessFlags::TRANSFER_WRITE,
			vk::PipelineStageFlags::TOP_OF_PIPE,
			vk::PipelineStageFlags::TRANSFER,
		),
		(vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL) => (
			vk::AccessFlags::TRANSFER_WRITE,
			vk::AccessFlags::SHADER_READ,
			vk::PipelineStageFlags::TRANSFER,
			vk::PipelineStageFlags::FRAGMENT_SHADER,
		),
		_ => return Err(anyhow!("Unsupported image layout transition!")),
	};

	// Access Parameters
	let subresource = vk::ImageSubresourceRange::builder()
		.aspect_mask(vk::ImageAspectFlags::COLOR)
		.base_mip_level(0)
		.level_count(mip_levels)
		.base_array_layer(0)
		.layer_count(1);

	// Sync
	let barrier = vk::ImageMemoryBarrier::builder()
		.old_layout(old_layout)
		.new_layout(new_layout)
		.src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
		.dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
		.image(image)
		.subresource_range(subresource)
		.src_access_mask(src_access_mask)
		.dst_access_mask(dst_access_mask);

	// Commands
    unsafe {
        device.cmd_pipeline_barrier(
            setup_command_buffer,
            src_stage_mask,
            dst_stage_mask,
            vk::DependencyFlags::empty(),
            &[] as &[vk::MemoryBarrier],
            &[] as &[vk::BufferMemoryBarrier],
            &[barrier],
	    );
    }

	Ok(())
}

/// Create a 2D view of a [`vk::Image`].
/// 
/// ## Arguments
/// 
/// - `device` (&[`Device`]) - The Vulkan device.
/// - `image` ([`vk::Image`]) - Image from which the view is created.
/// - `format` ([`vk::Format`]) - The image format, generally the same as the **swapchain**.
/// - `aspect` ([`vk::ImageAspectFlags`]).
/// - `mip_levels` (`u32`) - number of mip levels of the image (useful for texture).
/// 
/// ## Returns
/// 
/// - Result<[`vk::ImageView`]>.
///  
/// ## Examples
/// 
/// ```
/// use graphic_env::resources::create_image_view;
/// 
/// let view = create_image_view(
///     my_device,
///     my_image,
///     vk::Format::B8G8R8A8_SRGB,
///     1
/// );
/// ```
pub fn create_image_view(
    device: &Device,
    image: vk::Image,
    format: vk::Format,
    aspect: vk::ImageAspectFlags,
	view_type: vk::ImageViewType,
	base_mip_level: u32,
    mip_levels: u32,
	layer_count: u32,
) -> Result<vk::ImageView> {
    let subresource_range = vk::ImageSubresourceRange::builder()
        .aspect_mask(aspect)
        .base_mip_level(base_mip_level)
        .level_count(mip_levels)
        .base_array_layer(0)
        .layer_count(layer_count);

    let info = vk::ImageViewCreateInfo::builder()
        .image(image)
        .view_type(view_type)
        .format(format)
        .subresource_range(subresource_range);

    Ok(unsafe {device.create_image_view(&info, None)?})
}

/// From a list of `candidates` search for the first [`vk::Format`] in it for a [`vk::Image`].
/// This format **must** respect the choosen `tiling` and must be compatible with our `physical_device` features.
/// 
/// ## Arguments
/// 
/// - `instance` (&[`Instance`]) - A Vulkan Instance.
/// - `physical_device` ([`vk::PhysicalDevice`]) - Our physical device.
/// - `candidates` (&[[`vk::Format`]]) - All the possible [`vk::Format`] to search from, classified if possible from the most wanted (index 0) to the less wanted (max index).
/// - `tiling` ([`vk::ImageTiling`]) - The wanted image tiling with this image format.
/// - `features` ([`vk::ImageTiling`]) - The needed feature to implement with this image format.
/// 
/// ## Returns
/// 
/// - `Result<vk::Format>` - The first matching format from the `candidates` if possible.
/// 
/// ## Errors
/// 
/// No image format matched.
/// 
/// ## Examples
/// 
/// ```
/// use graphic_env::resources::get_supported_format;
/// 
/// let candidates = &[
///     vk::Format::D32_SFLOAT,
///     vk::Format::D32_SFLOAT_S8_UINT,
///     vk::Format::D24_UNORM_S8_UINT,
/// ];
/// 
/// let format = get_supported_format(
///     my_vulkan_instance,
///     my_physical_device,
///     candidates,
///     vk::ImageTiling::OPTIMAL,
///     vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT
/// );
/// ```
pub fn get_supported_format(
    instance: &Instance,
    physical_device: vk::PhysicalDevice,
    candidates: &[vk::Format],
    tiling: vk::ImageTiling,
    features: vk::FormatFeatureFlags,
) -> Result<vk::Format> {
    candidates
        .iter()
        .cloned()
        .find(|f | {
            let properties = unsafe { instance.get_physical_device_format_properties(physical_device, *f) };
            match tiling {
                vk::ImageTiling::LINEAR => properties.linear_tiling_features.contains(features),
                vk::ImageTiling::OPTIMAL => properties.optimal_tiling_features.contains(features),
                _ => false,
            }
        })
        .ok_or_else(|| anyhow!("Failed to find a supported format!"))
}

/// Calculates the number of levels in the mip chain.
///
/// Each level halves the previous one, so the count is how many times the largest
/// dimension can be halved, plus one for level 0 the original image.
///
/// See https://kylemayes.github.io/vulkanalia/quality/generating_mipmaps.html
#[inline]
pub fn full_mip_count(image_width: u32, image_height: u32) -> u32 {
	image_width.max(image_height).ilog2() + 1
}