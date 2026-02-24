mod app;
mod camera;
mod processing;

use app::{App, AppFlags};
use clap::{Parser, Subcommand};
use iced_layershell::reexport::{Anchor, KeyboardInteractivity, Layer};
use iced_layershell::settings::LayerShellSettings;
use iced_layershell::Application;
use iced_layershell::settings::Settings;
use std::io::Write;
use std::os::unix::net::UnixStream;

const SOCKET_PATH: &str = "/tmp/webcam-layer.sock";

#[derive(Parser)]
#[command(name = "webcam-layer", about = "Circular webcam overlay for Wayland")]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,

    /// Camera device path
    #[arg(long, default_value = "/dev/video0")]
    device: String,

    /// Overlay diameter in pixels
    #[arg(long, default_value_t = 200)]
    size: u32,

    /// Feather width in pixels
    #[arg(long, default_value_t = 15)]
    feather: u32,
}

#[derive(Subcommand)]
enum Commands {
    /// Toggle overlay visibility
    Toggle,
}

fn parse_device_index(device: &str) -> u32 {
    device
        .strip_prefix("/dev/video")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0)
}

fn send_toggle() {
    match UnixStream::connect(SOCKET_PATH) {
        Ok(mut stream) => {
            let _ = stream.write_all(b"toggle");
        }
        Err(e) => {
            eprintln!("Failed to connect to webcam-layer: {e}");
            eprintln!("Is webcam-layer running?");
            std::process::exit(1);
        }
    }
}

fn main() -> Result<(), iced_layershell::Error> {
    let cli = Cli::parse();

    match cli.command {
        Some(Commands::Toggle) => {
            send_toggle();
            Ok(())
        }
        None => {
            let flags = AppFlags {
                device_index: parse_device_index(&cli.device),
                diameter: cli.size,
                feather: cli.feather,
            };
            let diameter = flags.diameter;

            App::run(Settings {
                layer_settings: LayerShellSettings {
                    size: Some((diameter, diameter)),
                    anchor: Anchor::Top | Anchor::Left,
                    layer: Layer::Overlay,
                    exclusive_zone: -1,
                    keyboard_interactivity: KeyboardInteractivity::None,
                    margin: (50, 0, 0, 50),
                    ..Default::default()
                },
                flags,
                ..Default::default()
            })
        }
    }
}
