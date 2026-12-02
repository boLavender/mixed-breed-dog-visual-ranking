import gradio as gr
import spaces
from PIL import Image, ImageDraw, ImageOps
import tempfile
import os
from pathlib import Path

from predict_full_image import FullImagePredictor

# 服務啟動時只載入一次模型實例 (CPU 模式)
predictor = FullImagePredictor(device="cpu", threshold=0.7, face_conf=0.6)

@spaces.GPU
def analyze_dog(image_path):
    if image_path is None:
        return None, "請先上傳一張狗狗的照片！", {}, {}

    # 讀取圖片並做 EXIF 方向校正
    image = Image.open(image_path)
    image = ImageOps.exif_transpose(image).convert("RGB")

    # 呼叫推論介面
    result = predictor.predict(image_path)

    # 找不到有效犬臉時的例外處理
    if not result.get("ok", False):
        err = result.get("error", {})
        err_msg = err.get("message", "找不到清楚的犬臉，請換一張看得到狗臉的照片。") if isinstance(err, dict) else str(err)
        info_md = f"### 無法辨識\n\n**原因**：{err_msg}"
        return image, info_md, {}, result

    # 繪製犬臉定位紅框
    bbox = result.get("face_bbox_xyxy")
    img_display = image.copy()
    if bbox:
        draw = ImageDraw.Draw(img_display)
        draw.rectangle(bbox, outline="#FF3B30", width=5)

    # 整理前處理與分流資訊
    face_conf = result.get("face_confidence", 0.0)
    route = result.get("route", "A")
    threshold = result.get("a_threshold", 0.7)
    score_type = result.get("score_type", "sigmoid")

    if route == "A":
        route_desc = "🟢 **使用分支：模型 A (純種單一犬種)**\n模型 A 最高分達門檻，直接顯示。"
    else:
        route_desc = "🔵 **使用分支：模型 B (混血犬多標籤排序)**\n模型 A 分數未達 0.7，轉由模型 B 輸出前 3 個外觀相似候選。"

    info_md = f"""### 📍 前處理與分流資訊
- **犬臉偵測信心度**：`{face_conf:.4f}` (門檻 0.6)
- **分流門檻 (A)**：`{threshold}`
- **計分方式**：`{score_type}` *(模型原始回應分數，供排序參考，非 DNA 血統比例)*

{route_desc}
"""

    # 整理預測犬種清單與分數進度條 (供 gr.Label 顯示百分比長條圖)
    predictions = result.get("predictions", [])
    label_dict = {}
    for idx, pred in enumerate(predictions, start=1):
        breed = pred.get("breed", "未知品種")
        score = float(pred.get("score", 0.0))
        label_dict[f"第 {idx} 名：{breed}"] = score

    return img_display, info_md, label_dict, result


# 建立類 App 響應式介面
with gr.Blocks(title="混血犬外觀相似犬種辨識系統") as demo:
    gr.Markdown("# 混血犬外觀相似犬種辨識與排序")
    gr.Markdown("基於犬臉定位與資料淨化之雙模型分流系統（代表影像外觀相似性，非 DNA 血統比例）")

    input_img = gr.Image(type="filepath", label="請上傳或拍攝包含清楚狗臉的照片 (支援 JPG / PNG)")
    submit_btn = gr.Button("> 開始辨識", variant="primary")

    with gr.Row():
        output_img = gr.Image(type="pil", label="犬臉定位結果 (紅框處)")
        output_info = gr.Markdown(label="前處理與分流資訊")

    output_labels = gr.Label(label="外觀相似犬種排序 (模型原始分數)")

    with gr.Accordion("檢視後端回傳之完整 JSON 結構 ", open=False):
        output_json = gr.JSON()

    # 上傳圖片後自動執行，或點擊按鈕執行
    input_img.change(fn=analyze_dog, inputs=input_img, outputs=[output_img, output_info, output_labels, output_json])
    submit_btn.click(fn=analyze_dog, inputs=input_img, outputs=[output_img, output_info, output_labels, output_json])

if __name__ == "__main__":
    demo.launch()