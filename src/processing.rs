use image::{RgbImage, RgbaImage};

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub fn process_frame(rgb: &RgbImage, diameter: u32, feather: u32) -> RgbaImage {
    let resized = image::imageops::resize(
        rgb,
        diameter,
        diameter,
        image::imageops::FilterType::Triangle,
    );

    let mut rgba = RgbaImage::new(diameter, diameter);
    let cx = diameter as f32 / 2.0;
    let cy = diameter as f32 / 2.0;
    let r = diameter as f32 / 2.0;
    let r_inner = r - feather as f32;

    for y in 0..diameter {
        for x in 0..diameter {
            let dx = x as f32 - cx + 0.5;
            let dy = y as f32 - cy + 0.5;
            let d = (dx * dx + dy * dy).sqrt();

            let alpha = if d >= r {
                0u8
            } else if d <= r_inner {
                255u8
            } else {
                (255.0 * smoothstep(r, r_inner, d)) as u8
            };

            let src = resized.get_pixel(x, y);
            rgba.put_pixel(x, y, image::Rgba([src[0], src[1], src[2], alpha]));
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
        let result = process_frame(&rgb, 200, 10);
        assert_eq!(result.width(), 200);
        assert_eq!(result.height(), 200);
    }

    #[test]
    fn center_pixel_is_fully_opaque() {
        let rgb = white_rgb(640, 480);
        let diameter = 200;
        let result = process_frame(&rgb, diameter, 20);
        let center = result.get_pixel(diameter / 2, diameter / 2);
        assert_eq!(center[3], 255);
    }

    #[test]
    fn corner_pixel_is_fully_transparent() {
        let rgb = white_rgb(640, 480);
        let result = process_frame(&rgb, 200, 20);
        let corner = result.get_pixel(0, 0);
        assert_eq!(corner[3], 0);
    }

    #[test]
    fn feather_zone_has_intermediate_alpha() {
        let rgb = white_rgb(640, 480);
        let diameter = 200u32;
        let feather = 40u32;
        let result = process_frame(&rgb, diameter, feather);
        // Sample a pixel in the feather zone: on the edge of the circle at ~radius - feather/2
        let r = diameter as f32 / 2.0;
        let mid_feather = r - feather as f32 / 2.0;
        let px = (diameter as f32 / 2.0 + mid_feather * 0.707) as u32; // 45 degrees
        let py = (diameter as f32 / 2.0 + mid_feather * 0.707) as u32;
        let alpha = result.get_pixel(px.min(diameter - 1), py.min(diameter - 1))[3];
        assert!(alpha > 0 && alpha < 255, "feather alpha should be intermediate, got {alpha}");
    }

    #[test]
    fn minimum_diameter_does_not_panic() {
        let rgb = white_rgb(640, 480);
        let _result = process_frame(&rgb, 1, 0);
    }
}
