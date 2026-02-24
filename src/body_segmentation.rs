use crate::inference::load_model;
use image::RgbImage;
use ndarray::Array4;
use ort::session::Session;
use ort::value::Tensor;

pub struct BodySegmenter {
    session: Session,
}

impl BodySegmenter {
    pub fn new() -> Self {
        BodySegmenter {
            session: load_model("selfie_segmentation.onnx"),
        }
    }

    /// Returns 256x256 soft mask (0.0=background, 1.0=person).
    pub fn segment(&mut self, rgb: &RgbImage) -> Vec<f32> {
        let (input_w, input_h) = (256u32, 256u32);

        // Resize input to 256x256
        let resized =
            image::imageops::resize(rgb, input_w, input_h, image::imageops::FilterType::Triangle);

        // Build input tensor [1, 3, 256, 256] normalized to [0, 1]
        let mut input = Array4::<f32>::zeros((1, 3, input_h as usize, input_w as usize));
        for y in 0..input_h as usize {
            for x in 0..input_w as usize {
                let pixel = resized.get_pixel(x as u32, y as u32);
                for c in 0..3 {
                    input[[0, c, y, x]] = pixel[c] as f32 / 255.0;
                }
            }
        }

        // Create tensor and run inference
        let input_tensor = match Tensor::from_array(input) {
            Ok(t) => t,
            Err(_) => return vec![0.0; (input_w * input_h) as usize],
        };
        let outputs = match self.session.run(ort::inputs![input_tensor]) {
            Ok(o) => o,
            Err(_) => return vec![0.0; (input_w * input_h) as usize],
        };

        // Output: [1, 1, 256, 256] soft float mask
        match outputs[0].try_extract_tensor::<f32>() {
            Ok((_shape, data)) => data.iter().copied().collect(),
            Err(_) => vec![0.0; (input_w * input_h) as usize],
        }
    }
}
