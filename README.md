# MLLab — Interactive Machine Learning Playground

[![Tests](https://img.shields.io/badge/pytest-114%20passed-success)](https://github.com/iamuzzi-7523/ML_Lab)
[![Next.js](https://img.shields.io/badge/Next.js-16.4-black)](https://nextjs.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**MLLab** is a hands-on, full-stack visual educational environment designed to de-mystify classical machine learning algorithms. Instead of treating machine learning models as black boxes with opaque `.fit()` calls, MLLab implements every algorithm **from scratch using pure NumPy**, exposes every parameter update step-by-step via Server-Sent Events (SSE), and renders dynamic, interactive visualizers in real time.

Repository: **[https://github.com/iamuzzi-7523/ML_Lab](https://github.com/iamuzzi-7523/ML_Lab)**

---

## Key Highlights

- **5 Fundamental ML Algorithms Implemented From Scratch**:
  - **Linear Regression**: Ordinary Least Squares via Batch Gradient Descent & analytical Normal Equation.
  - **Logistic Regression**: Binary classification with Sigmoid probability link, Log-Loss (Binary Cross-Entropy), and gradient updates.
  - **K-Nearest Neighbours (KNN)**: Non-parametric instance-based classification with Euclidean metric and plurality voting.
  - **Decision Tree**: CART algorithm supporting Gini Impurity and Shannon Entropy with step-by-step BFS tree growth.
  - **Gaussian Naive Bayes**: Generative probabilistic classification with log-likelihoods, variance smoothing, and continuous normal PDF modeling.
- **Algorithm Knowledge Hub & Comparison Matrix (`/algorithms`)**:
  - Detailed catalog breaking down core intuition, mathematical formulation, hyperparameters, sweet spots, and trade-offs.
  - **1-Click Side-by-Side Algorithm Comparison Tool**: Instantly contrast any two algorithms across model paradigm, task type, target requirements, linearity, scaling sensitivity, outlier robustness, and computational complexity.
  - **When to Use What**: Interactive selection framework and compatibility cheat sheet.
- **Real-Time Visual Canvas Engine**:
  - Animated regression lines with dynamic vertical residual tracking.
  - 3D Cost Surface contour maps with gradient descent trajectories.
  - 2D Decision boundary canvases with confidence shading and Voronoi partitions.
  - Interactive Probe Tool: Click anywhere on canvas to classify test coordinates and inspect nearest neighbours.
  - BFS Decision Tree interactive node graph explorer.
  - Gaussian PDF curve visualizers per feature across classes.
- **Step-by-Step Training Replay**:
  - Scrub forward and backward through training iterations or tree split levels.
- **Dataset Lab & Anti-Leakage Preprocessing**:
  - Upload custom CSV datasets or generate synthetic benchmark datasets (linear trends, moons, circles, blobs, clusters).
  - Train/test splitting with rigorous leakage prevention (scalers fitted exclusively on training folds).
- **Persistent Experiment Tracking**:
  - SQLite database storing every training run, hyperparameter configuration, step history, and evaluation metrics (MSE, $R^2$, Accuracy, Precision, Recall, F1, Confusion Matrix).

---

## Tech Stack

| Component | Technologies |
|-----------|-------------|
| **Backend API** | Python 3.11+, FastAPI, NumPy, Pandas, SQLAlchemy (asyncio), SQLite, aiosqlite, Alembic |
| **Streaming Engine** | Server-Sent Events (SSE) via Starlette `StreamingResponse` |
| **Frontend UI** | Next.js 16 (App Router), TypeScript, Tailwind CSS, HTML5 Canvas API |
| **Math & Data Viz** | KaTeX, Recharts, Custom D3-inspired Canvas Renderers |
| **Testing** | Pytest, pytest-asyncio, HTTPX (114 automated unit & integration tests) |

---

## Quick Start

### System Prerequisites

- **Python**: 3.11 or newer (Python 3.11, 3.12, 3.13 supported)
- **Node.js**: 18.0 or newer
- **npm**: 9.0 or newer
- **Git**

---

### Method 1: One-Click Startup (Recommended)

#### On Windows:
Double-click `start_mllab.bat` in the project root, or execute:
```cmd
start_mllab.bat
```
*The batch script automatically verifies your environment, creates `venv/` if missing, installs Python dependencies, runs `npm install` if needed, starts both the backend and frontend in synchronized terminal windows, and opens `http://localhost:3000` in your default browser.*

#### On Linux / macOS:
```bash
chmod +x start_mllab.sh
./start_mllab.sh
```

---

### Method 2: Manual Step-by-Step Setup

#### 1. Clone the Repository
```bash
git clone https://github.com/iamuzzi-7523/ML_Lab.git
cd ML_Lab
```

#### 2. Backend Setup
```bash
# Create and activate Python virtual environment
python -m venv venv

# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

# Install backend dependencies
pip install --upgrade pip
pip install -r backend/requirements.txt

# Start the FastAPI backend
cd backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
- API Base URL: `http://127.0.0.1:8000`
- Interactive Swagger Documentation: `http://127.0.0.1:8000/docs`
- ReDoc Documentation: `http://127.0.0.1:8000/redoc`

#### 3. Frontend Setup (New Terminal)
```bash
cd frontend
npm install
npm run dev
```
- Web Application: `http://localhost:3000`

---

## Project Structure

```
ML_Lab/
├── backend/
│   ├── app/
│   │   ├── api/                     # FastAPI route endpoints
│   │   │   ├── datasets.py          # Upload, inspect, sample datasets
│   │   │   ├── experiments.py       # Experiment history & configs
│   │   │   ├── runs.py              # Run logs & metric retrieval
│   │   │   └── training.py          # SSE streaming training endpoints
│   │   ├── core/                    # App configuration & DB engine
│   │   ├── ml/                      # Hand-crafted ML algorithms (from scratch)
│   │   │   ├── base.py              # BaseEstimator abstract protocol
│   │   │   ├── cost_surface.py      # 3D parameter loss grid generators
│   │   │   ├── decision_tree.py     # CART tree induction (Gini/Entropy)
│   │   │   ├── knn.py               # K-Nearest Neighbours & Euclidean mesh
│   │   │   ├── linear_regression.py # Gradient Descent & Normal Eq
│   │   │   ├── logistic_regression.py # Binary Cross-Entropy GD
│   │   │   ├── metrics.py           # MSE, R2, Accuracy, F1, Confusion Matrix
│   │   │   └── naive_bayes.py       # Gaussian Naive Bayes & PDF curves
│   │   ├── models/                  # SQLAlchemy ORM models
│   │   ├── preprocessing/           # Leak-free scalers & train/test splitters
│   │   ├── schemas/                 # Pydantic validation schemas
│   │   ├── services/                # Business logic services
│   │   └── main.py                  # Application entry point
│   ├── scripts/                     # Seeders & synthetic data generators
│   ├── tests/                       # Comprehensive pytest suite (114 tests)
│   ├── alembic/                     # Database migrations
│   └── requirements.txt             # Backend dependencies
│
├── frontend/
│   ├── src/
│   │   ├── app/
│   │   │   ├── algorithms/          # Algorithm Guide & 2-Model Comparison Matrix
│   │   │   ├── datasets/            # Dataset upload, column viewer & stats
│   │   │   ├── experiments/         # Saved run history & metric tables
│   │   │   ├── playground/          # Main interactive training canvas
│   │   │   ├── globals.css          # Design system & dark mode tokens
│   │   │   └── layout.tsx           # Global sidebar navigation
│   │   ├── components/
│   │   │   ├── layout/              # Sidebar & navigation
│   │   │   ├── math/                # KaTeX formula rendering & derivation
│   │   │   ├── training/            # Step annotations & replay slider
│   │   │   ├── ui/                  # Tooltips, parameter badges, modals
│   │   │   └── visualizers/         # 2D Canvas & SVG visualizer modules
│   │   │       ├── classification/  # KNN, Logistic, Tree & Naive Bayes panels
│   │   │       └── regression/      # Residuals, loss curve & cost surface
│   │   ├── hooks/                   # useTrainingStream (SSE), useReplay
│   │   ├── lib/                     # Typed REST & streaming API client
│   │   └── types/                   # Unified TypeScript definitions
│   └── package.json
│
├── start_mllab.bat                  # Windows one-click automated launcher
├── start_mllab.sh                   # Linux / macOS automated launcher
└── README.md
```

---

## Algorithm Architecture Reference

| Algorithm | Task | Target Variable | Linearity | Feature Scaling | Training Complexity | Inference Complexity |
|-----------|------|-----------------|-----------|-----------------|---------------------|----------------------|
| **Linear Regression** | Regression | Continuous Numerical | Strictly Linear | Required for GD | $O(\text{iters} \cdot m \cdot d)$ | $O(d)$ |
| **Logistic Regression** | Classification | Discrete Binary (0 or 1) | Linear Boundary | Required for GD | $O(\text{iters} \cdot m \cdot d)$ | $O(d)$ |
| **K-Nearest Neighbours** | Classification | Discrete Multi/Binary | Non-Linear (Voronoi) | Critical / Mandatory | $O(1)$ (Lazy) | $O(m \cdot d)$ |
| **Decision Tree** | Classification | Discrete Multi/Binary | Non-Linear (Orthogonal) | Invariant (Not required) | $O(d \cdot m \log m)$ | $O(\text{depth})$ |
| **Gaussian Naive Bayes** | Classification | Discrete Multi/Binary | Non-Linear / Quadratic | Invariant | $O(m \cdot d)$ (Single pass) | $O(C \cdot d)$ |

Visit the in-app **Algorithm Knowledge Hub** at `http://localhost:3000/algorithms` for the interactive 1-click side-by-side comparison matrix.

---

## Running Automated Tests

Run the full backend test suite with Pytest:

```bash
# From the repository root with venv activated:
pytest backend/tests -v
```

All **114 automated tests** verify:
- Exact mathematical correctness against scikit-learn references.
- Leak-free train/test preprocessing pipelines.
- Edge cases: constant variance, tie-breaking, empty subsets, zero learning rates.
- SSE streaming payloads and step-by-step state preservation.

---

## Contributors

- **Mohammed Uzair** ([@iamuzzi-7523](https://github.com/iamuzzi-7523)) — *Creator & Lead Developer*
- **Mohammed Adnan** ([@Mohammed-Adnan7](https://github.com/Mohammed-Adnan7) · `mohammedadnand768@gmail.com`) — *Contributor*

---

## Contributing

1. Fork the repository `https://github.com/iamuzzi-7523/ML_Lab`.
2. Create your feature branch (`git checkout -b feature/new-visualizer`).
3. Commit your changes (`git commit -m 'feat: add support for polynomial regression'`).
4. Ensure all tests pass (`pytest backend/tests`).
5. Push to the branch (`git push origin feature/new-visualizer`).
6. Open a Pull Request.

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
