use crate::inference::load_model;
use image::RgbImage;
use ndarray::Array4;
use ort::session::Session;
use ort::value::Tensor;

pub struct FaceTracker {
    session: Session,
    smoothed: Option<(f32, f32)>,
    alpha: f32,
}

impl FaceTracker {
    pub fn new() -> Self {
        FaceTracker {
            session: load_model("ultraface-320.onnx"),
            smoothed: None,
            alpha: 0.3,
        }
    }

    /// Returns smoothed (cx, cy) in normalized [0,1] coords, or None if no face ever detected.
    pub fn track(&mut self, rgb: &RgbImage) -> Option<(f32, f32)> {
        let (input_w, input_h) = (320u32, 240u32);

        // Resize input to 320x240
        let resized =
            image::imageops::resize(rgb, input_w, input_h, image::imageops::FilterType::Triangle);

        // Build input tensor [1, 3, 240, 320] with ImageNet normalization
        let mean = [0.485f32, 0.456, 0.406];
        let std_dev = [0.229f32, 0.224, 0.225];

        let mut input = Array4::<f32>::zeros((1, 3, input_h as usize, input_w as usize));
        for y in 0..input_h as usize {
            for x in 0..input_w as usize {
                let pixel = resized.get_pixel(x as u32, y as u32);
                for c in 0..3 {
                    input[[0, c, y, x]] = (pixel[c] as f32 / 255.0 - mean[c]) / std_dev[c];
                }
            }
        }

        // Create ort tensor from ndarray and run inference
        let input_tensor = match Tensor::from_array(input) {
            Ok(t) => t,
            Err(_) => return self.smoothed,
        };
        let outputs = match self.session.run(ort::inputs![input_tensor]) {
            Ok(o) => o,
            Err(_) => return self.smoothed,
        };

        // UltraFace outputs: [0] = confidences [1, N, 2], [1] = boxes [1, N, 4]
        let confidences = outputs[0].try_extract_tensor::<f32>().ok();
        let boxes = outputs[1].try_extract_tensor::<f32>().ok();

        if let (Some((conf_shape, conf_data)), Some((_bbox_shape, bbox_data))) =
            (confidences, boxes)
        {
            let num_detections = conf_shape[1] as usize;

            // Find highest confidence face above threshold
            let mut best_conf = 0.7f32;
            let mut best_idx = None;

            for i in 0..num_detections {
                // conf_data layout: [1, N, 2] flattened => index [0, i, 1] = i * 2 + 1
                let face_conf = conf_data[i * 2 + 1];
                if face_conf > best_conf {
                    best_conf = face_conf;
                    best_idx = Some(i);
                }
            }

            if let Some(idx) = best_idx {
                // bbox_data layout: [1, N, 4] flattened => index [0, idx, j] = idx * 4 + j
                let x1 = bbox_data[idx * 4];
                let y1 = bbox_data[idx * 4 + 1];
                let x2 = bbox_data[idx * 4 + 2];
                let y2 = bbox_data[idx * 4 + 3];

                let cx = (x1 + x2) / 2.0;
                let cy = (y1 + y2) / 2.0;

                // EMA smoothing
                let smoothed = match self.smoothed {
                    Some((sx, sy)) => {
                        let new_x = self.alpha * cx + (1.0 - self.alpha) * sx;
                        let new_y = self.alpha * cy + (1.0 - self.alpha) * sy;
                        (new_x, new_y)
                    }
                    None => (cx, cy),
                };

                self.smoothed = Some(smoothed);
            }
            // If no face detected, keep last known position
        }

        self.smoothed
    }
}

/// Compute a square crop region centered on a face position.
/// Returns (x, y, w, h) in pixel coordinates.
pub fn face_crop(
    frame_w: u32,
    frame_h: u32,
    face_cx: f32,
    face_cy: f32,
    zoom: f32,
) -> (u32, u32, u32, u32) {
    let min_dim = frame_w.min(frame_h) as f32;
    let crop_size = (min_dim * zoom).max(1.0);

    // Center on face (face_cx, face_cy are normalized 0..1)
    let center_x = face_cx * frame_w as f32;
    let center_y = face_cy * frame_h as f32;

    // Compute top-left corner, clamped to frame boundaries
    let half = crop_size / 2.0;
    let x = (center_x - half)
        .max(0.0)
        .min((frame_w as f32 - crop_size).max(0.0));
    let y = (center_y - half)
        .max(0.0)
        .min((frame_h as f32 - crop_size).max(0.0));

    let crop_w = crop_size.min(frame_w as f32 - x) as u32;
    let crop_h = crop_size.min(frame_h as f32 - y) as u32;

    (x as u32, y as u32, crop_w, crop_h)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn face_crop_center() {
        let (x, y, w, h) = face_crop(640, 480, 0.5, 0.5, 0.6);
        // crop_size = 480 * 0.6 = 288
        // center_x = 320, center_y = 240
        // x = 320 - 144 = 176, y = 240 - 144 = 96
        assert_eq!(w, 288);
        assert_eq!(h, 288);
        assert_eq!(x, 176);
        assert_eq!(y, 96);
    }

    #[test]
    fn face_crop_clamps_to_bounds() {
        let (x, y, w, h) = face_crop(640, 480, 0.0, 0.0, 0.6);
        // crop_size = 288
        // center_x = 0, center_y = 0
        // x = max(0 - 144, 0) = 0, y = max(0 - 144, 0) = 0
        assert_eq!(x, 0);
        assert_eq!(y, 0);
        assert_eq!(w, 288);
        assert_eq!(h, 288);
    }

    #[test]
    fn face_crop_zoom_1() {
        let (x, y, w, h) = face_crop(640, 480, 0.5, 0.5, 1.0);
        // crop_size = 480 * 1.0 = 480
        // center_x = 320, center_y = 240
        // x = 320 - 240 = 80, y = 240 - 240 = 0
        assert_eq!(w, 480);
        assert_eq!(h, 480);
        assert_eq!(x, 80);
        assert_eq!(y, 0);
    }
}
