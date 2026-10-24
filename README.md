# MLLab — Interactive Machine Learning Playground

A hands-on, visual ML learning tool. Train real algorithms **from scratch**, watch them learn step-by-step, and probe the trained model — all in your browser.

![MLLab Screenshot](docs/screenshot.png)

---

## Features

| | |
|---|---|
| 📊 **5 algorithms** | Linear Regression, Logistic Regression, KNN, Decision Tree, Gaussian Naive Bayes |
| 🎬 **Live visualisation** | Decision boundaries, loss curves, Gaussian PDFs, BFS tree growth |
| ⏯ **Step-by-step replay** | Scrub through every gradient descent step or tree split |
| 🖱 **Click-to-probe** | Click anywhere on the canvas to instantly classify a point |
| 📁 **Your own data** | Upload any CSV or pick a built-in sample dataset |
| 🔬 **No black boxes** | Every algorithm is hand-coded in NumPy — no scikit-learn estimators |

---

## Tech Stack

**Backend** — Python / FastAPI / NumPy / SQLite / Server-Sent Events  
**Frontend** — Next.js 16 / TypeScript / Vanilla CSS / HTML5 Canvas

---

## Quick Start

### Prerequisites

| Tool | Minimum version |
|------|----------------|
| Python | 3.11 |
| Node.js | 18 |
| npm | 9 |

### 1 — Clone

```bash
git clone https://github.com/YOUR_USERNAME/mllab.git
cd mllab
```

### 2 — Backend

```bash
# Create and activate virtual environment
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

# Install dependencies
pip install -r backend/requirements.txt

# Start the API server
cd backend
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

The API is now running at **http://localhost:8000**  
Interactive docs: **http://localhost:8000/docs**

### 3 — Frontend

```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:3000** in your browser.

### Windows one-click launcher

```
double-click start_mllab.bat
```

> **First run:** the script expects `venv\` in the project root (created in step 2 above).

---

## Project Structure

```
mllab/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI application
│   │   ├── models/              # SQLite ORM models
│   │   ├── routers/             # API route handlers
│   │   ├── algorithms/          # ML implementations (from scratch)
│   │   │   ├── linear_regression.py
│   │   │   ├── logistic_regression.py
│   │   │   ├── knn.py
│   │   │   ├── decision_tree.py
│   │   │   └── naive_bayes.py
│   │   ├── preprocessing/       # Feature scaling, encoding
│   │   └── training/            # SSE streaming trainer base classes
│   ├── tests/                   # pytest suite (109 tests)
│   └── requirements.txt
│
├── frontend/
│   └── src/
│       ├── app/                 # Next.js pages (datasets, playground, experiments)
│       ├── components/
│       │   ├── visualizers/     # Canvas renderers (regression, classification)
│       │   ├── training/        # Replay controls, step annotations
│       │   ├── math/            # Live math panel
│       │   └── ui/              # Shared UI (tooltips, labels)
│       ├── hooks/               # useTrainingStream, useReplay
│       ├── lib/                 # Typed API client
│       └── types/               # TypeScript interfaces
│
├── start_mllab.bat              # Windows one-click launcher
└── README.md
```

---

## Algorithms

All algorithms are implemented **without** scikit-learn estimators.

| Algorithm | Key features |
|-----------|-------------|
| **Linear Regression** | Gradient descent + normal equation; live loss curve |
| **Logistic Regression** | Binary GD with BCE loss; live decision boundary line |
| **K-Nearest Neighbours** | Euclidean distance, brute-force; confidence-shaded boundary |
| **Decision Tree** | CART with Gini / Entropy; incremental BFS tree visualisation |
| **Gaussian Naive Bayes** | Log-space, var-smoothing; per-class PDF curves |

---

## Running Tests

```bash
cd backend
pytest tests/ -v
```

Expected: **109 tests passing**.

---

## Environment Variables

No environment variables are required for local development. Everything runs on localhost out of the box.

If you deploy to a server, you may want to set:

```bash
# backend/.env  (copy from .env.example)
DATABASE_URL=sqlite:///./mllab.db
CORS_ORIGINS=http://localhost:3000
```

---

## Contributing

1. Fork the repo
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Run the test suite: `pytest tests/ -v`
4. Open a pull request

---

## License

MIT — see [LICENSE](LICENSE) for details.
