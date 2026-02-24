use ort::session::Session;
use std::path::PathBuf;

/// Find a model file by name, looking in models/ relative to the executable, then cwd.
fn find_model_path(name: &str) -> Option<PathBuf> {
    // Try relative to executable
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let path = dir.join("models").join(name);
            if path.exists() {
                return Some(path);
            }
        }
    }
    // Try relative to cwd
    let path = PathBuf::from("models").join(name);
    if path.exists() {
        return Some(path);
    }
    None
}

pub fn load_model(name: &str) -> Session {
    let path = find_model_path(name)
        .unwrap_or_else(|| panic!("Model file not found: {name}. Place it in the models/ directory."));

    Session::builder()
        .expect("Failed to create ONNX session builder")
        .commit_from_file(&path)
        .unwrap_or_else(|e| panic!("Failed to load ONNX model {name}: {e}"))
}
