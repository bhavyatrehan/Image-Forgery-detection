"""Demo app v2: uses best_aug.pt, checks the input type, shows an 'uncertain' zone.   Run: python app_v2.py"""
import cv2, numpy as np, torch, gradio as gr
from PIL import Image

from common import build_model, ela_image, MEAN, STD
from jpeg_history import has_jpeg_history

CKPT = "best_aug.pt"
LOW, HIGH = 0.35, 0.65          # scores in this band are shown as "uncertain"
UNRELIABLE_BAND = (0.15, 0.85)  # for images WITHOUT JPEG traces: only very extreme scores produce a guess
NO_HISTORY_MODE = "guess"       # "guess" = give a clearly-labelled low-reliability guess; "refuse" = say CANNOT ASSESS
STD_LUM_SUM = 3688.0            # sum of the standard JPEG luminance quantisation table

device = "cuda" if torch.cuda.is_available() else "cpu"
model = build_model(pretrained=False).to(device)
model.load_state_dict(torch.load(CKPT, map_location=device))
model.eval()
mean = torch.tensor(MEAN).view(1, 3, 1, 1).to(device)
std = torch.tensor(STD).view(1, 3, 1, 1).to(device)


def estimate_jpeg_quality(img):
    """Rough quality estimate from the file's quantisation table (None if unavailable)."""
    q = getattr(img, "quantization", None)
    if not q:
        return None
    table = q.get(0) if 0 in q else list(q.values())[0]
    scale = 100.0 * float(sum(table)) / STD_LUM_SUM
    quality = (200 - scale) / 2 if scale <= 100 else 5000 / scale
    return int(round(max(1, min(100, quality))))


def gradcam(x, cls):
    feats = model.forward_features(x)
    feats.retain_grad()
    logits = model.forward_head(feats)
    model.zero_grad()
    logits[0, cls].backward()
    w = feats.grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * feats).sum(1))[0].detach().cpu().numpy()
    cam = cv2.resize(cam, (x.shape[3], x.shape[2]))
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


def predict(path, treat_as_jpeg=False):
    if path is None:
        return "Upload an image to begin.", None, None, None
    try:
        raw = Image.open(path)
        fmt = raw.format
        quality = estimate_jpeg_quality(raw) if fmt == "JPEG" else None
        pil = raw.convert("RGB")
    except Exception as e:
        return f"Could not read this file: {e}", None, None, None

    ela = ela_image(pil)
    x = torch.from_numpy(np.asarray(ela)).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
    x = ((x - mean) / std).requires_grad_(True)
    with torch.enable_grad():
        probs = torch.softmax(model(x), 1)[0].detach().cpu().numpy()
        cls = int(probs.argmax())
        cam = gradcam(x, cls)
    p_t = float(probs[1])

    has_hist, gscore, dip = has_jpeg_history(pil)
    reliable = (fmt == "JPEG") or has_hist or bool(treat_as_jpeg)
    gtxt = (f"grid {gscore:.2f}" if gscore is not None else "grid n/a") + (f", dip {dip:.2f}" if dip is not None else ", dip n/a")

    warnings = []
    if fmt != "JPEG" and treat_as_jpeg and not has_hist:
        warnings.append(f"The automatic check found no JPEG traces ({gtxt}), but you told the app this image was originally a JPEG, "
                        "so it is analysed like one. That is only right if it really was (for example a JPEG saved as PNG without resizing).")
    elif fmt != "JPEG" and has_hist:
        warnings.append(f"This file is {fmt or 'in an unknown format'}, but JPEG compression traces were found in its pixels "
                        f"({gtxt}), so it is analysed like a JPEG.")
    elif not reliable:
        warnings.append(f"**No JPEG compression traces found** (file type: {fmt or 'unknown'}; {gtxt}). The method relies on "
                        "them. For images like this the model was only about 55-59% accurate in testing (Columbia), barely above "
                        "chance. Treat any result as a low-reliability guess.")
    if quality is not None and quality < 60:
        warnings.append(f"Estimated JPEG quality is about {quality}. Heavily compressed images are much harder for this model.")
    if min(pil.size) < 128:
        warnings.append("This image is very small, so there is little evidence to analyse.")

    lo, hi = (LOW, HIGH) if reliable else UNRELIABLE_BAND
    if not reliable and NO_HISTORY_MODE == "refuse":
        verdict = "CANNOT ASSESS (no JPEG traces)"
    else:
        if lo <= p_t <= hi:
            label = "UNCERTAIN"
        else:
            label = "TAMPERED" if p_t > hi else "AUTHENTIC"
        verdict = label if reliable else f"{label} (LOW-RELIABILITY GUESS)" if label != "UNCERTAIN" else "UNCERTAIN"
    if reliable:
        text = f"### Verdict: {verdict}\nModel score P(tampered) = **{p_t:.2f}** (a score, not a guarantee)\n\n"
    else:
        text = f"### Verdict: {verdict}\nRaw model score P(tampered) = {p_t:.2f} (low reliability for this kind of image)\n\n"
    if warnings:
        text += "\n\n".join("WARNING: " + w for w in warnings) + "\n\n"
    text += ("*Research demo trained on CASIA v2: about 88% accurate on its held-out clean test images, roughly 65-80% on "
             "recompressed or resized ones, and near chance on images without JPEG traces from other datasets. "
             "The heatmap shows where the model looked, not a forgery mask.*")

    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)[:, :, ::-1]
    base = np.asarray(pil.resize((224, 224)))
    overlay = cv2.addWeighted(base, 0.55, heat, 0.45, 0)
    return text, {"authentic": 1 - p_t, "tampered": p_t}, np.asarray(ela), overlay


demo = gr.Interface(
    fn=predict,
    inputs=[gr.Image(type="filepath", label="Upload an image (JPEG, PNG, WebP, BMP, TIFF)"),
            gr.Checkbox(label="This non-JPEG file was originally a JPEG (skip the automatic check)", value=False)],
    outputs=[gr.Markdown(label="Result"), gr.Label(label="Model score"),
             gr.Image(label="ELA map"), gr.Image(label="Grad-CAM overlay")],
    title="AI-Based Image Forgery Detection (ELA + EfficientNet-B0)",
    description="Research demo for splicing / copy-move detection. Works best on JPEG photos; other formats are accepted, and the app checks whether the pixels still carry JPEG traces before deciding how much to trust the result.",
)

if __name__ == "__main__":
    demo.launch()
