<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&height=200&text=Bond%20Yield%20Curve%20Modeller&fontAlign=50&fontAlignY=40&color=gradient&customColorList=6,8,12,14,20&fontColor=ffffff&fontSize=36&fontStyle=bold" width="100%"/>
</p>

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=22&pause=1000&color=9333EA&center=true&vCenter=true&width=700&lines=Bond+Yield+Curve+Modeller;FRED+API+%7C+Nelson-Siegel+Model;Inversion+History+%7C+Rate+Shift+Simulation;NumPy+%7C+SciPy+%7C+Plotly+%7C+Streamlit" alt="Typing SVG" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white"/>
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-MIT-9333EA?style=for-the-badge"/>
</p>

---

## Overview

**Bond Yield Curve Modeller** is an interactive financial analytics app that fetches live US Treasury yield data from the **Federal Reserve Economic Data (FRED)** API, fits the **Nelson-Siegel** parametric model, and provides a rich suite of analytical tools — all inside a sleek dark-purple Streamlit dashboard.

Whether you're studying yield curve inversions, simulating rate shock scenarios, or comparing today's curve against any historical snapshot, this tool has you covered.

---

## Features

| Feature | Description |
|---|---|
| 📈 **Live Yield Curve** | Fetches real-time Treasury yields across 11 tenors, overlays Nelson-Siegel fitted curve, and displays inversion status |
| 📉 **Inversion History** | Plots the 2Y–10Y spread from 1990 to present with NBER recession shading |
| 🔮 **Rate Shift Simulator** | Interactive sliders to shift each tenor by ±300 bps; computes duration-convexity price impact |
| 📊 **Historical Comparison** | Date-picker to compare any historical yield curve snapshot against today |
| 🎯 **Demo Mode** | Runs with hardcoded sample data when no API key is set — zero setup required |

---

## Yield Curve Tenors

| Label | Series ID | Maturity |
|---|---|---|
| 1M | DGS1MO | 1 Month |
| 3M | DGS3MO | 3 Months |
| 6M | DGS6MO | 6 Months |
| 1Y | DGS1 | 1 Year |
| 2Y | DGS2 | 2 Years |
| 3Y | DGS3 | 3 Years |
| 5Y | DGS5 | 5 Years |
| 7Y | DGS7 | 7 Years |
| 10Y | DGS10 | 10 Years |
| 20Y | DGS20 | 20 Years |
| 30Y | DGS30 | 30 Years |

---

## Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/isamkhan1809/bond-yield-curve-modeller.git
cd bond-yield-curve-modeller
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set your FRED API key

Get a free API key at [fred.stlouisfed.org/docs/api/api_key.html](https://fred.stlouisfed.org/docs/api/api_key.html)

```bash
# macOS / Linux
export FRED_API_KEY="your_api_key_here"

# Windows (PowerShell)
$env:FRED_API_KEY = "your_api_key_here"
```

> **No key?** The app runs in **Demo Mode** with sample data automatically.

### 4. Launch the app

```bash
streamlit run app.py
```

Open your browser to `http://localhost:8501`

---

## Models Used

### Nelson-Siegel Model

The **Nelson-Siegel** model represents the yield curve as a parametric function of maturity `t`:

$$y(t) = \beta_0 + \beta_1 \cdot \frac{1 - e^{-t/\tau}}{t/\tau} + \beta_2 \cdot \left(\frac{1 - e^{-t/\tau}}{t/\tau} - e^{-t/\tau}\right)$$

| Parameter | Interpretation |
|---|---|
| β₀ | Long-run yield level (as t → ∞) |
| β₁ | Short-run slope component |
| β₂ | Medium-term curvature / hump |
| τ | Decay factor controlling where the hump peaks |

Parameters are estimated by minimising the sum of squared residuals using **L-BFGS-B** (via SciPy).

### Duration-Convexity Approximation

Bond price sensitivity to yield changes is approximated as:

$$\frac{\Delta P}{P} \approx -D^* \cdot \Delta y + \frac{1}{2} \cdot C \cdot (\Delta y)^2$$

where D\* is **Modified Duration** and C is **Convexity**, both computed analytically from discounted cash flows.

---

## Project Structure

```
bond-yield-curve-modeller/
├── app.py                  # Streamlit application (4 tabs)
├── model/
│   ├── __init__.py
│   ├── fred_client.py      # FRED API data fetching + fallback
│   └── curve_math.py       # Nelson-Siegel + bond analytics
├── requirements.txt
└── README.md
```

---

## License

This project is licensed under the **MIT License**.

---

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&height=120&section=footer&color=gradient&customColorList=6,8,12,14,20" width="100%"/>
</p>
