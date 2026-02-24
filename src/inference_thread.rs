use crate::body_segmentation::BodySegmenter;
use crate::face_detection::FaceTracker;
use image::RgbImage;
use std::sync::mpsc;
use std::thread;

pub struct InferenceResult {
    pub face_center: Option<(f32, f32)>,
    pub body_mask: Option<Vec<f32>>,
}

pub struct InferenceThread {
    frame_tx: mpsc::SyncSender<RgbImage>,
    result_rx: mpsc::Receiver<InferenceResult>,
    latest_result: Option<InferenceResult>,
}

impl InferenceThread {
    pub fn spawn(face_detect: bool, body_feather: bool) -> Self {
        let (frame_tx, frame_rx) = mpsc::sync_channel::<RgbImage>(1);
        let (result_tx, result_rx) = mpsc::channel::<InferenceResult>();

        thread::spawn(move || {
            let mut face_tracker = if face_detect {
                Some(FaceTracker::new())
            } else {
                None
            };
            let mut body_segmenter = if body_feather {
                Some(BodySegmenter::new())
            } else {
                None
            };

            while let Ok(frame) = frame_rx.recv() {
                let face_center = face_tracker.as_mut().and_then(|t| t.track(&frame));
                let body_mask = body_segmenter.as_mut().map(|s| s.segment(&frame));

                let _ = result_tx.send(InferenceResult {
                    face_center,
                    body_mask,
                });
            }
        });

        InferenceThread {
            frame_tx,
            result_rx,
            latest_result: None,
        }
    }

    /// Send a frame for inference (non-blocking, drops if busy).
    pub fn send_frame(&self, frame: &RgbImage) {
        let _ = self.frame_tx.try_send(frame.clone());
    }

    /// Poll for latest inference result. Returns the most recent result if available.
    pub fn poll(&mut self) -> Option<&InferenceResult> {
        // Drain all pending results, keeping only the latest
        while let Ok(result) = self.result_rx.try_recv() {
            self.latest_result = Some(result);
        }
        self.latest_result.as_ref()
    }
}
