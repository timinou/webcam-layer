use image::RgbImage;
use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{
    CameraFormat, CameraIndex, FrameFormat, RequestedFormat, RequestedFormatType, Resolution,
};
use nokhwa::Camera;
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::Duration;

pub struct CameraThread {
    rx: Receiver<RgbImage>,
}

impl CameraThread {
    pub fn spawn(device_index: u32) -> Self {
        let (tx, rx) = mpsc::channel();

        thread::spawn(move || {
            let format = CameraFormat::new(
                Resolution::new(640, 480),
                FrameFormat::MJPEG,
                30,
            );
            let requested = RequestedFormat::new::<RgbFormat>(
                RequestedFormatType::Closest(format),
            );

            let mut camera = match Camera::new(CameraIndex::Index(device_index), requested) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("Failed to open camera: {e}");
                    return;
                }
            };

            if let Err(e) = camera.open_stream() {
                eprintln!("Failed to open camera stream: {e}");
                return;
            }

            loop {
                match camera.frame() {
                    Ok(buffer) => {
                        if let Ok(img) = buffer.decode_image::<RgbFormat>() {
                            if tx.send(img).is_err() {
                                break;
                            }
                        }
                    }
                    Err(_) => {
                        thread::sleep(Duration::from_millis(10));
                    }
                }
            }
        });

        CameraThread { rx }
    }

    /// Drain all pending frames and return only the most recent one.
    pub fn latest_frame(&self) -> Option<RgbImage> {
        let mut latest = None;
        while let Ok(frame) = self.rx.try_recv() {
            latest = Some(frame);
        }
        latest
    }
}
