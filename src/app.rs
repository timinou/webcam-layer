use crate::camera::CameraThread;
use crate::face_detection::face_crop;
use crate::inference_thread::InferenceThread;
use crate::processing::{process_frame, FeatherColor};
use iced::event::{self, Event};
use iced::mouse;
use iced::widget::image;
use iced::{Color, Element, Length, Point, Subscription, Task, Theme};
use iced_layershell::to_layer_message;
use iced_layershell::Appearance;
use std::io::Read;
use std::os::unix::net::UnixListener;
use std::sync::mpsc::{self, Receiver};
use std::time::Duration;

const SOCKET_PATH: &str = "/tmp/webcam-layer.sock";
const MIN_DIAMETER: u32 = 100;
const MAX_DIAMETER: u32 = 600;
const SCROLL_STEP: f32 = 20.0;

pub struct AppFlags {
    pub device_index: u32,
    pub diameter: u32,
    pub feather_pct: f32,
    pub feather_color: FeatherColor,
    pub face_detect: bool,
    pub crop_zoom: f32,
    pub body_feather: bool,
}

impl Default for AppFlags {
    fn default() -> Self {
        Self {
            device_index: 0,
            diameter: 200,
            feather_pct: 8.0,
            feather_color: FeatherColor::Black,
            face_detect: false,
            crop_zoom: 0.6,
            body_feather: false,
        }
    }
}

fn feather_px(pct: f32, diameter: u32) -> u32 {
    ((pct / 100.0) * diameter as f32).round() as u32
}

pub struct App {
    camera: CameraThread,
    toggle_rx: Receiver<()>,
    current_handle: Option<image::Handle>,
    last_rgb: Option<::image::RgbImage>,
    diameter: u32,
    feather_pct: f32,
    feather_color: FeatherColor,
    crop_zoom: f32,
    inference: Option<InferenceThread>,
    margin_left: i32,
    margin_top: i32,
    cursor_position: Point,
    dragging: bool,
    visible: bool,
}

#[to_layer_message]
#[derive(Debug, Clone)]
pub enum Message {
    Tick,
    IcedEvent(Event),
}

impl iced_layershell::Application for App {
    type Flags = AppFlags;
    type Message = Message;
    type Theme = Theme;
    type Executor = iced::executor::Default;

    fn new(flags: Self::Flags) -> (Self, Task<Self::Message>) {
        let camera = CameraThread::spawn(flags.device_index);
        let toggle_rx = spawn_socket_listener();

        let inference = if flags.face_detect || flags.body_feather {
            Some(InferenceThread::spawn(flags.face_detect, flags.body_feather))
        } else {
            None
        };

        (
            App {
                camera,
                toggle_rx,
                current_handle: None,
                last_rgb: None,
                diameter: flags.diameter,
                feather_pct: flags.feather_pct,
                feather_color: flags.feather_color,
                crop_zoom: flags.crop_zoom,
                inference,
                margin_left: 50,
                margin_top: 50,
                cursor_position: Point::ORIGIN,
                dragging: false,
                visible: true,
            },
            Task::none(),
        )
    }

    fn namespace(&self) -> String {
        "webcam-layer".to_string()
    }

    fn theme(&self) -> Self::Theme {
        Theme::Dark
    }

    fn style(&self, _theme: &Self::Theme) -> Appearance {
        Appearance {
            background_color: Color::TRANSPARENT,
            text_color: Color::WHITE,
        }
    }

    fn update(&mut self, message: Self::Message) -> Task<Self::Message> {
        match message {
            Message::Tick => {
                // Check for toggle command
                if self.toggle_rx.try_recv().is_ok() {
                    let action = self.compute_toggle();
                    let margins = match action {
                        ToggleAction::Show { margins } | ToggleAction::Hide { margins } => margins,
                    };
                    return Task::done(Message::MarginChange(margins));
                }

                // Check for new camera frame
                if self.visible {
                    if let Some(frame) = self.camera.latest_frame() {
                        // Send frame to inference thread if active
                        if let Some(ref inference) = self.inference {
                            inference.send_frame(&frame);
                        }

                        // Get inference results
                        let (crop, body_mask_data) =
                            self.get_inference_results(&frame);

                        let feather = feather_px(self.feather_pct, self.diameter);
                        let body_mask_ref = body_mask_data
                            .as_ref()
                            .map(|d| (d.as_slice(), 256u32, 256u32));
                        let processed = process_frame(
                            &frame,
                            self.diameter,
                            feather,
                            self.feather_color,
                            crop,
                            body_mask_ref,
                        );
                        self.current_handle = Some(image::Handle::from_rgba(
                            self.diameter,
                            self.diameter,
                            processed.into_raw(),
                        ));
                        self.last_rgb = Some(frame);
                    }
                }

                Task::none()
            }

            Message::IcedEvent(event) => match event {
                Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)) => {
                    self.dragging = true;
                    Task::none()
                }

                Event::Mouse(mouse::Event::CursorMoved { position }) => {
                    if self.dragging {
                        let dx = (position.x - self.cursor_position.x) as i32;
                        let dy = (position.y - self.cursor_position.y) as i32;
                        self.margin_left += dx;
                        self.margin_top += dy;
                    }
                    self.cursor_position = position;
                    if self.dragging {
                        return Task::done(Message::MarginChange((
                            self.margin_top,
                            0,
                            0,
                            self.margin_left,
                        )));
                    }
                    Task::none()
                }

                Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)) => {
                    self.dragging = false;
                    Task::none()
                }

                Event::Mouse(mouse::Event::WheelScrolled { delta }) => {
                    let scroll_y = match delta {
                        mouse::ScrollDelta::Lines { y, .. } => y,
                        mouse::ScrollDelta::Pixels { y, .. } => y / 20.0,
                    };

                    let change = (scroll_y * SCROLL_STEP) as i32;
                    let new_diameter =
                        (self.diameter as i32 + change).clamp(MIN_DIAMETER as i32, MAX_DIAMETER as i32)
                            as u32;

                    if new_diameter != self.diameter {
                        self.diameter = new_diameter;
                        // Reprocess current frame at new size
                        if let Some(rgb) = self.last_rgb.clone() {
                            let (crop, body_mask_data) =
                                self.get_inference_results(&rgb);

                            let feather = feather_px(self.feather_pct, self.diameter);
                            let body_mask_ref = body_mask_data
                                .as_ref()
                                .map(|d| (d.as_slice(), 256u32, 256u32));
                            let processed = process_frame(
                                &rgb,
                                self.diameter,
                                feather,
                                self.feather_color,
                                crop,
                                body_mask_ref,
                            );
                            self.current_handle = Some(image::Handle::from_rgba(
                                self.diameter,
                                self.diameter,
                                processed.into_raw(),
                            ));
                        }
                        return Task::done(Message::SizeChange((self.diameter, self.diameter)));
                    }
                    Task::none()
                }

                _ => Task::none(),
            },

            // Layer shell generated messages are handled by the framework
            _ => unreachable!(),
        }
    }

    fn view(&self) -> Element<'_, Self::Message, Self::Theme, iced::Renderer> {
        if let Some(handle) = &self.current_handle {
            image::Image::new(handle.clone())
                .width(Length::Fill)
                .height(Length::Fill)
                .into()
        } else {
            iced::widget::container(iced::widget::Space::new(Length::Fill, Length::Fill))
                .width(Length::Fill)
                .height(Length::Fill)
                .into()
        }
    }

    fn subscription(&self) -> Subscription<Self::Message> {
        Subscription::batch(vec![
            iced::time::every(Duration::from_millis(33)).map(|_| Message::Tick),
            event::listen().map(Message::IcedEvent),
        ])
    }
}

/// Result of a toggle operation, independent of iced runtime.
#[derive(Debug, PartialEq)]
pub enum ToggleAction {
    Show { margins: (i32, i32, i32, i32) },
    Hide { margins: (i32, i32, i32, i32) },
}

impl App {
    /// Pure toggle logic: returns the action to take without touching iced types.
    pub fn compute_toggle(&mut self) -> ToggleAction {
        self.visible = !self.visible;
        if self.visible {
            ToggleAction::Show {
                margins: (self.margin_top, 0, 0, self.margin_left),
            }
        } else {
            self.current_handle = None;
            ToggleAction::Hide {
                margins: (-10000, 0, 0, -10000),
            }
        }
    }

    /// Poll the inference thread for face/body results and compute crop + body mask.
    fn get_inference_results(
        &mut self,
        frame: &::image::RgbImage,
    ) -> (Option<(u32, u32, u32, u32)>, Option<Vec<f32>>) {
        let mut crop = None;
        let mut body_mask_data = None;

        if let Some(ref mut inference) = self.inference {
            if let Some(result) = inference.poll() {
                crop = result.face_center.map(|(cx, cy)| {
                    face_crop(frame.width(), frame.height(), cx, cy, self.crop_zoom)
                });
                body_mask_data = result.body_mask.clone();
            }
        }

        (crop, body_mask_data)
    }
}

fn spawn_socket_listener() -> Receiver<()> {
    let (tx, rx) = mpsc::channel();

    std::thread::spawn(move || {
        let _ = std::fs::remove_file(SOCKET_PATH);
        let listener = match UnixListener::bind(SOCKET_PATH) {
            Ok(l) => l,
            Err(e) => {
                eprintln!("Failed to bind toggle socket: {e}");
                return;
            }
        };

        for stream in listener.incoming() {
            if let Ok(mut stream) = stream {
                let mut buf = [0u8; 64];
                if let Ok(n) = stream.read(&mut buf) {
                    if &buf[..n] == b"toggle" {
                        let _ = tx.send(());
                    }
                }
            }
        }
    });

    rx
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Create an App suitable for testing toggle logic (no camera, no socket).
    fn test_app() -> App {
        let (_tx, rx) = mpsc::channel();
        App {
            camera: CameraThread::spawn(u32::MAX), // won't open a real device
            toggle_rx: rx,
            current_handle: None,
            last_rgb: None,
            diameter: 300,
            feather_pct: 10.0,
            feather_color: FeatherColor::Black,
            crop_zoom: 0.6,
            inference: None,
            margin_left: 50,
            margin_top: 80,
            cursor_position: Point::ORIGIN,
            dragging: false,
            visible: true,
        }
    }

    #[test]
    fn toggle_visible_to_hidden() {
        let mut app = test_app();
        assert!(app.visible);

        let action = app.compute_toggle();
        assert!(!app.visible);
        assert_eq!(
            action,
            ToggleAction::Hide {
                margins: (-10000, 0, 0, -10000)
            }
        );
        assert!(app.current_handle.is_none());
    }

    #[test]
    fn toggle_hidden_to_visible_restores_margins() {
        let mut app = test_app();
        app.visible = false;

        let action = app.compute_toggle();
        assert!(app.visible);
        assert_eq!(
            action,
            ToggleAction::Show {
                margins: (80, 0, 0, 50)
            }
        );
    }

    #[test]
    fn toggle_round_trip_preserves_position() {
        let mut app = test_app();
        let original_left = app.margin_left;
        let original_top = app.margin_top;

        // hide
        app.compute_toggle();
        assert!(!app.visible);

        // show
        let action = app.compute_toggle();
        assert!(app.visible);
        assert_eq!(
            action,
            ToggleAction::Show {
                margins: (original_top, 0, 0, original_left)
            }
        );
    }
}
