import streamlit as st
import folium
from streamlit_folium import st_folium
from PIL import Image
from ultralytics import YOLO
import numpy as np
from collections import Counter

# Page configuration
st.set_page_config(layout="wide", page_title="Distributed Pest Detection - Multan")

# 1. Load YOLO model
@st.cache_resource
def load_yolo_model():
    return YOLO("yolo_pest.pt")

model = load_yolo_model()

# 2. Database of Smart Traps deployed across Multan, Punjab
SMART_TRAPS = {
    "Trap_01": {
        "name": "Smart Trap 01 - Cotton Field A",
        "lat": 30.23082,
        "lon": 71.40772,
        "image_path": "0a3f82b5_png_jpg.rf.c497aab56295d769358ca5609a1bfbbf.jpg"
    },
    "Trap_02": {
        "name": "Smart Trap 02 - Mango Orchard B",
        "lat": 30.29184, 
        "lon": 71.67164,
        "image_path": "1-25-_png.rf.dbd5d091b43a660523ee3945cad893b2.jpg"
    },
    "Trap_03": {
        "name": "Smart Trap 03 - Wheat Field C",
        "lat": 30.09035,
        "lon": 71.34174,
        "image_path": "0b98125b_png.rf.e79747eb52a739065d36da96a435b9cb.jpg"
    }
}

st.title("🌾 Distributed Smart Trap Pest Detection")
st.subheader("Multan Region, Punjab, Pakistan")

# Create two dashboard columns
col1, col2 = st.columns([3, 2])

with col1:
    st.markdown("### Field Traps Location")
    # Center map on Multan, Punjab
    m = folium.Map(location=[30.1575, 71.5249], zoom_start=11)
    
    # Add trap markers to map
    for trap_id, info in SMART_TRAPS.items():
        folium.Marker(
            location=[info["lat"], info["lon"]],
            popup=info["name"],
            tooltip=info["name"],
            icon=folium.Icon(color="green", icon="bug", prefix="fa")
        ).add_to(m)

    # Render interactive map and return user click data
    map_data = st_folium(m, width="stretch", height=500)

    # Section below the map for detection summary metrics
    st.markdown("---")
    st.markdown("### 📊 Trap Identification Summary")
    
    if "detection_counts" in st.session_state and st.session_state["detection_counts"]:
        counts = st.session_state["detection_counts"]
        total_pests = sum(counts.values())
        
        st.write(f"**Total Identified Pests:** `{total_pests}`")
        
        metric_cols = st.columns(len(counts))
        for idx, (class_name, count) in enumerate(counts.items()):
            with metric_cols[idx]:
                st.metric(label=class_name, value=count)
    else:
        st.info("No pest detection run yet. Select a trap on the right and click **Run YOLO Pest Detection**.")

with col2:
    st.markdown("### Trap Diagnostic & Detection")
    
    clicked_data = map_data.get("last_object_clicked")
    
    selected_trap = None
    if clicked_data:
        clicked_lat = clicked_data.get("lat")
        clicked_lon = clicked_data.get("lng")
        
        for t_id, data in SMART_TRAPS.items():
            if abs(data["lat"] - clicked_lat) < 0.001 and abs(data["lon"] - clicked_lon) < 0.001:
                selected_trap = data
                break

    if selected_trap:
        st.success(f"Selected: **{selected_trap['name']}**")
        
        # Reset state if switching to a new trap
        if st.session_state.get("current_trap") != selected_trap["name"]:
            st.session_state["current_trap"] = selected_trap["name"]
            st.session_state["detection_counts"] = None
            st.session_state["annotated_image"] = None

        try:
            image = Image.open(selected_trap["image_path"])
        except FileNotFoundError:
            st.warning("Sample image not found on disk. Generated dummy canvas for demo.")
            image = Image.fromarray(np.uint8(np.random.rand(400, 400, 3) * 255))

        st.image(image, caption="Latest Captured Image from Trap", width="stretch")
        
        # Trigger button
        if st.button("Run YOLO Pest Detection", type="primary"):
            with st.spinner("Analyzing pest activity..."):
                results = model(image)
                
                # Plot annotated image bounding boxes
                res_plotted = results[0].plot()
                
                # Extract class names and frequency counts
                boxes = results[0].boxes
                cls_ids = boxes.cls.cpu().numpy().astype(int)
                class_names = [model.names[cid] for cid in cls_ids]
                counts = Counter(class_names)
                
                # Store results into session state so both columns survive st.rerun()
                st.session_state["annotated_image"] = res_plotted
                st.session_state["detection_counts"] = dict(counts)
                
                st.rerun()

        # Display annotated image if available in session state
        if st.session_state.get("annotated_image") is not None:
            st.markdown("#### Detection Results")
            st.image(st.session_state["annotated_image"], caption="Annotated Pests", width="stretch")
    else:
        st.info("👈 Click on any Smart Trap icon on the map to inspect captured images and run predictions.")