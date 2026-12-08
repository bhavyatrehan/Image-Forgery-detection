import io
import timm
from PIL import Image, ImageChops, ImageEnhance

IMG_SIZE = 224
CLASSES = ["authentic", "tampered"]   # matches ImageFolder alphabetical order: 0, 1
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def ela_image(img, quality=90, size=IMG_SIZE):
    """Error Level Analysis: resave as JPEG, amplify the difference."""
    img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    resaved = Image.open(buf)
    diff = ImageChops.difference(img, resaved)
    max_diff = max(e[1] for e in diff.getextrema()) or 1
    diff = ImageEnhance.Brightness(diff).enhance(255.0 / max_diff)
    return diff.resize((size, size), Image.BILINEAR)


def build_model(pretrained=True):
    return timm.create_model("efficientnet_b0", pretrained=pretrained,
                             num_classes=2, drop_rate=0.3)
