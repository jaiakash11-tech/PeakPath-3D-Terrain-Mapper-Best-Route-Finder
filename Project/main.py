import streamlit as st
from PIL import Image
import numpy as np
import cv2
import plotly.graph_objects as go
from scipy.ndimage import maximum_filter, gaussian_filter
import heapq

st.set_page_config(page_title="🗻 Smart 3D Terrain Analyzer", layout="wide")
st.title("🗻 Smart 3D Terrain Analyzer – Accurate Best Route")

# Sidebar settings
st.sidebar.header("⚙ Settings")
gaussian_sigma = st.sidebar.slider("Terrain Smoothness (Gaussian Sigma)", 0.5, 5.0, 2.0, 0.1)
danger_percentile = st.sidebar.slider("Danger Slope Percentile Threshold", 50, 100, 75, 1)

uploaded_file = st.file_uploader(
    "📂 Drag & drop a mountain/satellite image here or click to browse",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image Preview", use_column_width=True)

    img = np.array(image)
    if img.shape[-1] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    img_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    img_gray = cv2.resize(img_gray, (200, 200))

    # Smooth terrain
    terrain = gaussian_filter(img_gray.astype(float), sigma=gaussian_sigma)
    terrain = (terrain - terrain.min()) / (terrain.max() - terrain.min()) * 255

    # Slope and danger zones
    gx, gy = np.gradient(terrain)
    slope = np.sqrt(gx*2 + gy*2)
    danger_mask = slope > np.percentile(slope, danger_percentile)
    safety_map = np.where(danger_mask, 1, 0)

    # START and PEAK
    peak = np.unravel_index(np.argmax(terrain), terrain.shape)
    start = np.unravel_index(np.argmin(terrain), terrain.shape)

    # Hills detection
    neighborhood = maximum_filter(terrain, size=10)
    hills = np.where((terrain == neighborhood) & (terrain > np.percentile(terrain, 60)))

    # --- A* pathfinding for best route ---
    def astar(start, goal, terrain, slope, danger_mask):
        h, w = terrain.shape
        open_set = []
        heapq.heappush(open_set, (0, start))
        came_from = {}
        g_score = {start: 0}

        def heuristic(a, b):
            return np.sqrt((a[0]-b[0])*2 + (a[1]-b[1])*2)

        while open_set:
            _, current = heapq.heappop(open_set)
            if current == goal:
                break
            y, x = current
            for dy in [-1,0,1]:
                for dx in [-1,0,1]:
                    ny, nx = y+dy, x+dx
                    if 0 <= ny < h and 0 <= nx < w:
                        neighbor = (ny, nx)
                        dist = np.sqrt(dy*2 + dx*2)
                        slope_penalty = slope[ny, nx]
                        danger_penalty = 50 if danger_mask[ny, nx] else 0
                        tentative_g = g_score[current] + dist*(1+slope_penalty/10) + danger_penalty
                        if neighbor not in g_score or tentative_g < g_score[neighbor]:
                            g_score[neighbor] = tentative_g
                            f_score = tentative_g + heuristic(neighbor, goal)
                            heapq.heappush(open_set, (f_score, neighbor))
                            came_from[neighbor] = current

        # Reconstruct path
        path = []
        node = goal
        while node != start:
            path.append(node)
            node = came_from.get(node, start)
        path.append(start)
        path = path[::-1]
        return path

    path = astar(start, peak, terrain, slope, danger_mask)
    route_y, route_x = zip(*path)

    # 3D Surface
    colorscale = [[0, "green"], [0.5, "yellow"], [1, "red"]]
    norm_slope = slope / slope.max()
    fig = go.Figure(data=[go.Surface(
        z=terrain,
        surfacecolor=norm_slope,
        colorscale=colorscale,
        cmin=0, cmax=1,
        showscale=True,
        lighting=dict(ambient=0.6, diffuse=0.7, specular=0.5, roughness=0.5),
        lightposition=dict(x=100, y=100, z=100)
    )])

    # Mark START & PEAK
    fig.add_scatter3d(
        x=[start[1]], y=[start[0]], z=[terrain[start]],
        mode="markers+text",
        marker=dict(size=8, color="green", symbol="circle"),
        text=["START"], textposition="bottom center"
    )
    fig.add_scatter3d(
        x=[peak[1]], y=[peak[0]], z=[terrain[peak]],
        mode="markers+text",
        marker=dict(size=8, color="red", symbol="diamond"),
        text=["PEAK"], textposition="bottom center"
    )

    # Hills
    fig.add_scatter3d(
        x=hills[1], y=hills[0], z=terrain[hills],
        mode="markers",
        marker=dict(size=4, color="orange", symbol="diamond-open"),
        name="Hills"
    )

    # Best route
    fig.add_scatter3d(
        x=route_x, y=route_y, z=terrain[route_y, route_x],
        mode="lines",
        line=dict(color="blue", width=4),
        name="Best Route"
    )

    # Layout
    fig.update_layout(
        title="🌄 3D Terrain Analysis with Accurate Best Route (A*)",
        scene=dict(
            xaxis=dict(title="X"),
            yaxis=dict(title="Y"),
            zaxis=dict(title="Height"),
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.2))
        ),
        width=900, height=700,
        margin=dict(l=50, r=50, t=80, b=50),
        paper_bgcolor="rgba(245,245,245,1)",
        plot_bgcolor="rgba(245,245,245,1)"
    )

    st.plotly_chart(fig)

    # Summary
    st.markdown("### 📝 Mountain Summary")
    st.markdown(f"- Minimum Height: {terrain.min():.2f}")
    st.markdown(f"- Maximum Height: {terrain.max():.2f}")
    st.markdown(f"- Number of Hills Detected: {len(hills[0])}")
    st.markdown(f"- Average Slope: {slope.mean():.2f}")
    st.markdown(f"- Danger Areas (Slope > {danger_percentile}th percentile): {np.sum(danger_mask)} pixels")
    st.markdown(f"- Best Route Length: {len(route_x)} steps")

    st.success("✅ Analysis Complete: START, PEAK, Hills, and Accurate Best Route marked")