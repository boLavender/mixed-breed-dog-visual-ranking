import streamlit as st
from PIL import Image, ImageDraw, ImageOps
import tempfile
import os
from pathlib import Path

# 匯入推論類別
from predict_full_image import FullImagePredictor

st.set_page_config(page_title="混血犬外觀相似犬種辨識系統", page_icon="🐶", layout="centered")

st.title("混血犬外觀相似犬種辨識與排序")
st.caption("基於犬臉定位與資料淨化之雙模型分流系統（本結果代表影像外觀相似性）")

# 服務啟動時只載入一次模型實例
@st.cache_resource
def load_predictor():
    return FullImagePredictor(device="cpu", threshold=0.7, face_conf=0.6)

predictor = load_predictor()

uploaded_file = st.file_uploader("請上傳一張包含清楚狗臉的照片 (支援 JPG / JPEG / PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # 儲存暫存檔以供 predictor.predict() 讀取
    suffix = Path(uploaded_file.name).suffix or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name

    # 讀取並校正方向
    image = Image.open(tmp_path)
    image = ImageOps.exif_transpose(image).convert("RGB")

    with st.spinner("正在進行犬臉定位與品種分流分析..."):
        result = predictor.predict(tmp_path)

    # 刪除暫存檔
    if os.path.exists(tmp_path):
        os.remove(tmp_path)

    # ok 欄位判斷是否成功
    if not result.get("ok", False):
        st.image(image, caption="上傳的照片", use_container_width=True)
        # 對齊 predict_full_image.py 的 error 格式
        err = result.get("error", {})
        err_msg = err.get("message", "找不到清楚的犬臉，請換一張看得到狗臉的照片。") if isinstance(err, dict) else str(err)
        st.error(f"無法辨識：{err_msg}")
    else:
        # 繪製犬臉定位紅框
        bbox = result.get("face_bbox_xyxy")  # [x1, y1, x2, y2]
        img_display = image.copy()
        if bbox:
            draw = ImageDraw.Draw(img_display)
            draw.rectangle(bbox, outline="#FF3B30", width=5)

        col1, col2 = st.columns([1.2, 1])
        with col1:
            st.image(img_display, caption="犬臉定位結果 (紅框處)", use_container_width=True)
        with col2:
            st.markdown("### 前處理與分流資訊")
            face_conf = result.get("face_confidence", 0.0)
            route = result.get("route", "A")
            threshold = result.get("a_threshold", 0.7)
            score_type = result.get("score_type", "sigmoid")

            st.write(f"- **犬臉偵測信心度**：`{face_conf:.4f}`")
            st.write(f"- **分流門檻 (A)**：`{threshold}`")
            if route == "A":
                st.success("**使用分支：模型 A **\n\n模型 A 最高分達門檻，直接顯示該犬種。")
            else:
                st.info("**使用分支：模型 B **\n\n模型 A 分數未達門檻，轉由模型 B 輸出前 3 個候選。")

        st.divider()

        # 顯示預測結果
        st.subheader("預測結果: 外觀相似犬種排序")
        st.caption(f"計分方式：`{score_type}`（模型原始回應分數，供排序參考）")

        predictions = result.get("predictions", [])
        for idx, pred in enumerate(predictions, start=1):
            breed = pred.get("breed", "未知品種")
            score = pred.get("score", 0.0)

            st.markdown(f"**第 {idx} 名：{breed}**  (分數：`{score:.4f}`)")
            st.progress(min(max(float(score), 0.0), 1.0))

        with st.expander("檢視後端回傳之完整 JSON 結構"):
            st.json(result)