import io
import json
import time

import requests
import streamlit as st
from PIL import Image

API_URL = "http://127.0.0.1:8000"
st.set_page_config(
    page_title="CIN AI",
    page_icon="🇹🇳",
    layout="wide",
)
st.markdown(
    """
    <style>
    .main-title {
        text-align: center;
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 5px;
    }
    .subtitle {
        text-align: center;
        color: #777;
        font-size: 18px;
        margin-bottom: 30px;
    }
    .success-box {
        padding: 15px;
        border-radius: 10px;
        background-color: #e8f5e9;
        border: 1px solid #81c784;
        margin-bottom: 15px;
    }
    .warning-box {
        padding: 15px;
        border-radius: 10px;
        background-color: #fff8e1;
        border: 1px solid #ffca28;
        margin-bottom: 15px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="main-title">🇹🇳 CIN AI</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="subtitle">'
    "Intelligent Tunisian Identity Card Information Extraction"
    "</div>",
    unsafe_allow_html=True,
)
with st.sidebar:
    st.header("⚙️ Configuration")
    st.write("Backend API")
    st.code(
        API_URL,
        language="text",
    )
    st.divider()
    st.markdown(
        """
        **Pipeline**
        1. 📷 Image upload
        2. 🔎 PaddleOCR
        3. 📊 OCR reliability
        4. 🤖 Qwen if required
        5. ✅ Validation
        6. 📄 Structured JSON
        """
    )
    st.divider()
    # Health check
    if st.button(
        "🔄 Check Backend",
        use_container_width=True,
    ):
        try:
            response = requests.get(
                f"{API_URL}/health",
                timeout=5,
            )
            if response.status_code == 200:
                health = response.json()
                if health.get("pipeline_loaded"):
                    st.success("Backend + pipeline ready")
                else:
                    st.warning("Backend running, pipeline not loaded")
            else:
                st.error("Backend returned an error")
        except requests.exceptions.ConnectionError:
            st.error("FastAPI is not running")
st.subheader("📷 Upload your Tunisian CIN")
uploaded_file = st.file_uploader(
    "Choose a CIN image",
    type=[
        "jpg",
        "jpeg",
        "png",
        "webp",
    ],
)
if uploaded_file is not None:
    image_bytes = uploaded_file.getvalue()
    try:
        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")
    except Exception as e:
        st.error(
            f"Invalid image: {e}"
        )
        st.stop()
    col1, col2 = st.columns(
        [1, 1]
    )
    with col1:
        st.markdown(
            "### 🖼️ Document"
        )
        st.image(
            image,
            use_container_width=True,
        )
        st.caption(
            f"Size: {image.width} × {image.height}"
        )
        st.caption(
            f"File: {uploaded_file.name}"
        )
    with col2:
        st.markdown(
            "### 🚀 Analysis"
        )
        st.write(
            "The image will be processed by "
            "the CIN AI pipeline."
        )
        analyze = st.button(
            "🔍 Analyze CIN",
            type="primary",
            use_container_width=True,
        )
        if analyze:
            progress = st.progress(0)
            status = st.empty()
            status.info(
                "Connecting to CIN AI backend..."
            )
            progress.progress(10)
            start_time = time.perf_counter()
            try:
                response = requests.post(
                    f"{API_URL}/extract",
                    files={
                        "file": (
                            uploaded_file.name,
                            image_bytes,
                            uploaded_file.type,
                        )
                    },
                    timeout=300,
                )
                progress.progress(90)
                elapsed = (
                    time.perf_counter()
                    - start_time
                )
                if response.status_code != 200:
                    status.error(
                        "API returned an error."
                    )
                    st.code(
                        response.text
                    )
                    st.stop()
                api_response = response.json()
                # FastAPI:
                #
                # {
                #     "success": true,
                #     "result": {...}
                # }
                if not api_response.get("success"):
                    status.error(
                        "Extraction failed."
                    )
                    st.json(
                        api_response
                    )
                    st.stop()
                result = api_response.get(
                    "result",
                    {},
                )
                progress.progress(100)
                status.success(
                    "Analysis completed successfully."
                )
                # Save result
                st.session_state["result"] = result
                st.session_state["elapsed"] = elapsed
            except requests.exceptions.ConnectionError:
                status.error(
                    "Cannot connect to FastAPI."
                )
                st.info(
                    "Start the backend with:"
                )
                st.code(
                    "python -m uvicorn "
                    "app.api.main:app --reload"
                )
            except requests.exceptions.Timeout:
                status.error(
                    "Request timed out."
                )
                st.warning(
                    "The AI pipeline took too long to respond."
                )
            except requests.exceptions.JSONDecodeError:
                status.error(
                    "FastAPI returned invalid JSON."
                )
                st.code(
                    response.text
                )
            except Exception as e:
                status.error(
                    f"Unexpected error: {e}"
                )
if "result" in st.session_state:
    result = st.session_state["result"]
    elapsed = st.session_state.get(
        "elapsed",
        0,
    )
    st.divider()
    st.header(
        "📄 Extraction Results"
    )
    valid = result.get(
        "valid",
        False,
    )
    source = result.get(
        "source",
        "unknown",
    )
    ocr_score = result.get(
        "ocr_score",
        0,
    )
    if valid:
        st.markdown(
            """
            <div class="success-box">
            ✅ <b>Document successfully processed</b>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="warning-box">
            ⚠️ <b>Document requires attention</b>
            </div>
            """,
            unsafe_allow_html=True,
        )
    performance = result.get(
        "performance",
        {},
    )
    st.subheader(
        "⚡ Performance"
    )
    col1, col2, col3, col4 = st.columns(
        4
    )
    with col1:
        st.metric(
            "Source",
            source.upper(),
        )
    with col2:
        st.metric(
            "OCR Score",
            f"{ocr_score:.3f}",
        )
    with col3:
        st.metric(
            "OCR Time",
            f"{performance.get('ocr_time', 0):.2f}s",
        )
    with col4:
        st.metric(
            "Qwen Time",
            f"{performance.get('qwen_time', 0):.2f}s",
        )
    st.metric(
        "Total Processing Time",
        f"{performance.get('total_time', elapsed):.2f}s",
    )
    data = result.get(
        "data",
        {},
    )
    st.subheader(
        "👤 Identity Information"
    )
    fields = [
        (
            "Document Type",
            "document_type",
        ),
        (
            "CIN Number",
            "cin_number",
        ),
        (
            "First Name",
            "first_name",
        ),
        (
            "Last Name",
            "last_name",
        ),
        (
            "Date of Birth",
            "date_of_birth",
        ),
        (
            "Place of Birth",
            "place_of_birth",
        ),
        (
            "Nationality",
            "nationality",
        ),
        (
            "Gender",
            "gender",
        ),
        (
            "Expiry Date",
            "expiry_date",
        ),
    ]
    for label, key in fields:
        value = data.get(
            key
        )
        if value is None or value == "":
            value = "Not detected"
        col1, col2 = st.columns(
            [1, 2]
        )
        with col1:
            st.markdown(
                f"**{label}**"
            )
        with col2:
            st.write(
                value
            )
    errors = result.get(
        "errors",
        [],
    )
    if errors:
        st.subheader(
            "⚠️ Validation"
        )
        for error in errors:
            st.warning(
                error
            )
    with st.expander(
        "🔎 OCR Raw Results"
    ):
        ocr_text = result.get(
            "ocr_text",
            [],
        )
        if ocr_text:
            for item in ocr_text:
                text = item.get(
                    "text",
                    "",
                )
                confidence = item.get(
                    "confidence",
                    0,
                )
                st.write(
                    f"**{text}** — "
                    f"confidence: "
                    f"{confidence:.3f}"
                )
        else:
            st.info(
                "No OCR text detected."
            )
    with st.expander(
        "🧾 Raw JSON"
    ):
        st.json(
            result
        )
    json_data = json.dumps(
        result,
        ensure_ascii=False,
        indent=2,
    )
    st.download_button(
        label="⬇️ Download JSON",
        data=json_data,
        file_name="cin_result.json",
        mime="application/json",
        use_container_width=True,
    )