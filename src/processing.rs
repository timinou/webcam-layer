use image::{RgbImage, RgbaImage};

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum FeatherColor {
    #[default]
    Black,
    Transparent,
}

fn gaussian_blur(data: &mut Vec<f32>, width: u32, height: u32, sigma: f32) {
    let radius = (sigma * 3.0).ceil() as i32;
    let kernel_size = (2 * radius + 1) as usize;
    let mut kernel = vec![0.0f32; kernel_size];
    let mut sum = 0.0f32;
    for i in 0..kernel_size {
        let x = (i as i32 - radius) as f32;
        let val = (-x * x / (2.0 * sigma * sigma)).exp();
        kernel[i] = val;
        sum += val;
    }
    for k in kernel.iter_mut() {
        *k /= sum;
    }

    let w = width as usize;
    let h = height as usize;

    // Horizontal pass
    let mut temp = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0f32;
            for ki in 0..kernel_size {
                let sx = (x as i32 + ki as i32 - radius).clamp(0, w as i32 - 1) as usize;
                acc += data[y * w + sx] * kernel[ki];
            }
            temp[y * w + x] = acc;
        }
    }

    // Vertical pass
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0f32;
            for ki in 0..kernel_size {
                let sy = (y as i32 + ki as i32 - radius).clamp(0, h as i32 - 1) as usize;
                acc += temp[sy * w + x] * kernel[ki];
            }
            data[y * w + x] = acc;
        }
    }
}

fn resize_mask(src: &[f32], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<f32> {
    let mut dst = vec![0.0f32; (dst_w * dst_h) as usize];
    let sx = src_w as f32 / dst_w as f32;
    let sy = src_h as f32 / dst_h as f32;

    for dy in 0..dst_h {
        for dx in 0..dst_w {
            let fx = dx as f32 * sx;
            let fy = dy as f32 * sy;
            let x0 = (fx.floor() as u32).min(src_w - 1);
            let y0 = (fy.floor() as u32).min(src_h - 1);
            let x1 = (x0 + 1).min(src_w - 1);
            let y1 = (y0 + 1).min(src_h - 1);
            let xf = fx - fx.floor();
            let yf = fy - fy.floor();

            let v00 = src[(y0 * src_w + x0) as usize];
            let v10 = src[(y0 * src_w + x1) as usize];
            let v01 = src[(y1 * src_w + x0) as usize];
            let v11 = src[(y1 * src_w + x1) as usize];

            let val = v00 * (1.0 - xf) * (1.0 - yf)
                + v10 * xf * (1.0 - yf)
                + v01 * (1.0 - xf) * yf
                + v11 * xf * yf;
            dst[(dy * dst_w + dx) as usize] = val;
        }
    }

    dst
}

pub fn process_frame(
    rgb: &RgbImage,
    diameter: u32,
    feather: u32,
    feather_color: FeatherColor,
    crop: Option<(u32, u32, u32, u32)>,
    body_mask: Option<(&[f32], u32, u32)>,
) -> RgbaImage {
    let source = match crop {
        Some((cx, cy, cw, ch)) => {
            let cropped = image::imageops::crop_imm(rgb, cx, cy, cw, ch).to_image();
            image::imageops::resize(
                &cropped,
                diameter,
                diameter,
                image::imageops::FilterType::Triangle,
            )
        }
        None => image::imageops::resize(
            rgb,
            diameter,
            diameter,
            image::imageops::FilterType::Triangle,
        ),
    };

    let mut rgba = RgbaImage::new(diameter, diameter);
    let cx = diameter as f32 / 2.0;
    let cy = diameter as f32 / 2.0;
    let r = diameter as f32 / 2.0;
    let r_inner = r - feather as f32;

    // Prepare body mask if provided
    let blurred_mask = body_mask.map(|(mask_data, mask_w, mask_h)| {
        let mut resized = resize_mask(mask_data, mask_w, mask_h, diameter, diameter);
        let sigma = (feather as f32 / 3.0).max(1.0);
        gaussian_blur(&mut resized, diameter, diameter, sigma);
        resized
    });

    for y in 0..diameter {
        for x in 0..diameter {
            let dx = x as f32 - cx + 0.5;
            let dy = y as f32 - cy + 0.5;
            let d = (dx * dx + dy * dy).sqrt();

            let circle_t = if d >= r {
                0.0
            } else if d <= r_inner {
                1.0
            } else {
                smoothstep(r, r_inner, d)
            };

            let t = match &blurred_mask {
                Some(mask) => {
                    let body_t = mask[(y * diameter + x) as usize];
                    body_t.min(circle_t)
                }
                None => circle_t,
            };

            let src = source.get_pixel(x, y);

            let pixel = match feather_color {
                FeatherColor::Transparent => {
                    image::Rgba([src[0], src[1], src[2], (255.0 * t) as u8])
                }
                FeatherColor::Black => {
                    let aa = if d > r - 2.0 {
                        ((r - d) / 2.0 * 255.0).clamp(0.0, 255.0) as u8
                    } else {
                        255
                    };
                    image::Rgba([
                        (src[0] as f32 * t) as u8,
                        (src[1] as f32 * t) as u8,
                        (src[2] as f32 * t) as u8,
                        aa,
                    ])
                }
            };

            rgba.put_pixel(x, y, pixel);
        }
    }

    rgba
}

#[cfg(test)]
mod tests {
    use super::*;

    fn white_rgb(w: u32, h: u32) -> RgbImage {
        RgbImage::from_pixel(w, h, image::Rgb([255, 255, 255]))
    }

    #[test]
    fn output_dimensions_match_diameter() {
        let rgb = white_rgb(640, 480);
        let result = process_frame(&rgb, 200, 10, FeatherColor::Transparent, None, None);
        assert_eq!(result.width(), 200);
        assert_eq!(result.height(), 200);
    }

    #[test]
    fn center_pixel_is_fully_opaque() {
        let rgb = white_rgb(640, 480);
        let diameter = 200;
        let result = process_frame(&rgb, diameter, 20, FeatherColor::Transparent, None, None);
        let center = result.get_pixel(diameter / 2, diameter / 2);
        assert_eq!(center[3], 255);
    }

    #[test]
    fn corner_pixel_is_fully_transparent() {
        let rgb = white_rgb(640, 480);
        let result = process_frame(&rgb, 200, 20, FeatherColor::Transparent, None, None);
        let corner = result.get_pixel(0, 0);
        assert_eq!(corner[3], 0);
    }

    #[test]
    fn feather_zone_has_intermediate_alpha() {
        let rgb = white_rgb(640, 480);
        let diameter = 200u32;
        let feather = 40u32;
        let result = process_frame(&rgb, diameter, feather, FeatherColor::Transparent, None, None);
        // Sample a pixel in the feather zone: on the edge of the circle at ~radius - feather/2
        let r = diameter as f32 / 2.0;
        let mid_feather = r - feather as f32 / 2.0;
        let px = (diameter as f32 / 2.0 + mid_feather * 0.707) as u32; // 45 degrees
        let py = (diameter as f32 / 2.0 + mid_feather * 0.707) as u32;
        let alpha = result.get_pixel(px.min(diameter - 1), py.min(diameter - 1))[3];
        assert!(
            alpha > 0 && alpha < 255,
            "feather alpha should be intermediate, got {alpha}"
        );
    }

    #[test]
    fn minimum_diameter_does_not_panic() {
        let rgb = white_rgb(640, 480);
        let _result = process_frame(&rgb, 1, 0, FeatherColor::Transparent, None, None);
    }

    #[test]
    fn black_feather_center_is_opaque_white() {
        let rgb = white_rgb(640, 480);
        let diameter = 200;
        let result = process_frame(&rgb, diameter, 20, FeatherColor::Black, None, None);
        let center = result.get_pixel(diameter / 2, diameter / 2);
        assert_eq!(center[0], 255);
        assert_eq!(center[1], 255);
        assert_eq!(center[2], 255);
        assert_eq!(center[3], 255);
    }

    #[test]
    fn black_feather_edge_fades_to_black() {
        let rgb = white_rgb(640, 480);
        let diameter = 200u32;
        let feather = 40u32;
        let result = process_frame(&rgb, diameter, feather, FeatherColor::Black, None, None);
        let r = diameter as f32 / 2.0;
        let mid_feather = r - feather as f32 / 2.0;
        let px = (diameter as f32 / 2.0 + mid_feather * 0.707) as u32;
        let py = (diameter as f32 / 2.0 + mid_feather * 0.707) as u32;
        let pixel = result.get_pixel(px.min(diameter - 1), py.min(diameter - 1));
        // RGB should be reduced (blended toward black)
        assert!(
            pixel[0] < 255,
            "R channel should be reduced in feather zone, got {}",
            pixel[0]
        );
    }

    #[test]
    fn black_feather_outer_edge_has_aa() {
        let rgb = white_rgb(640, 480);
        let diameter = 200u32;
        let result = process_frame(&rgb, diameter, 20, FeatherColor::Black, None, None);
        // Pixel very close to the outer edge (within 2px of radius)
        let r = diameter as f32 / 2.0;
        // Find a pixel at distance r - 1.0 from center (inside circle but within 2px AA zone)
        let d_target = r - 1.0;
        let px = (diameter as f32 / 2.0 + d_target * 0.707) as u32;
        let py = (diameter as f32 / 2.0 + d_target * 0.707) as u32;
        let pixel = result.get_pixel(px.min(diameter - 1), py.min(diameter - 1));
        assert!(
            pixel[3] < 255,
            "Alpha near outer edge should be < 255 for AA, got {}",
            pixel[3]
        );
    }

    #[test]
    fn crop_subregion() {
        // Create 640x480 image: top-left quadrant red, rest blue
        let mut rgb = RgbImage::from_pixel(640, 480, image::Rgb([0, 0, 255]));
        for y in 0..240 {
            for x in 0..320 {
                rgb.put_pixel(x, y, image::Rgb([255, 0, 0]));
            }
        }
        let diameter = 100;
        let result = process_frame(
            &rgb,
            diameter,
            0,
            FeatherColor::Transparent,
            Some((0, 0, 320, 240)),
            None,
        );
        let center = result.get_pixel(diameter / 2, diameter / 2);
        // Center pixel should be red (from the cropped red quadrant)
        assert_eq!(center[0], 255, "center R should be 255");
        assert_eq!(center[1], 0, "center G should be 0");
        assert_eq!(center[2], 0, "center B should be 0");
    }

    #[test]
    fn body_mask_all_ones_matches_circle() {
        let rgb = white_rgb(640, 480);
        let diameter = 100u32;
        let feather = 10u32;

        let circle_only = process_frame(
            &rgb,
            diameter,
            feather,
            FeatherColor::Transparent,
            None,
            None,
        );

        let mask = vec![1.0f32; 64 * 48]; // arbitrary mask size, all 1.0
        let with_mask = process_frame(
            &rgb,
            diameter,
            feather,
            FeatherColor::Transparent,
            None,
            Some((&mask, 64, 48)),
        );

        // Compare center and a few edge pixels
        for &(x, y) in &[(50, 50), (10, 10), (90, 50), (50, 90)] {
            let c = circle_only.get_pixel(x, y);
            let m = with_mask.get_pixel(x, y);
            // Allow small differences due to blur smoothing the all-1.0 mask
            let diff = (c[3] as i32 - m[3] as i32).unsigned_abs();
            assert!(
                diff <= 2,
                "Pixel ({x},{y}): circle_only alpha={}, with_mask alpha={}, diff={diff}",
                c[3],
                m[3]
            );
        }
    }
}
