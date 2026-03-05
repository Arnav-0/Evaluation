# 🧪 Multimodal Fusion Evaluation Framework

A comprehensive evaluation system for comparing different fusion strategies in multimodal document question-answering systems.

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Fusion Strategies](#fusion-strategies)
- [Quick Start](#quick-start)
- [Evaluation Pipeline](#evaluation-pipeline)
- [Configuration](#configuration)
- [Results Analysis](#results-analysis)
- [Dependencies](#dependencies)
- [API Endpoints](#api-endpoints)

## 🎯 Overview

This evaluation framework compares three different multimodal fusion approaches for document Q&A:

- **Early Fusion**: Combines text and image features before similarity matching
- **Late Fusion**: Separately retrieves text and image content, then combines scores
- **Hybrid Fusion**: Blends both early and late fusion strategies

The system evaluates performance on both **numeric** and **text-based** questions using a comprehensive set of metrics.

## 🏗️ Architecture

```
Evalution/
├── early/              # Early fusion implementation
│   └── main_earlyfusion.py
├── late/               # Late fusion implementation  
│   └── main_latefusion.py
├── hybrid/             # Hybrid fusion implementation
│   └── main_hybridfusion.py
├── common/             # Shared utilities
│   ├── model_server.py # AI model inference server
│   └── utils.py        # Document processing utilities
├── eval/               # Evaluation pipeline
│   ├── run_eval.py     # Main evaluation script
│   ├── queries.csv     # Test questions and answers
│   ├── results.csv     # Detailed results
│   └── summary.csv     # Performance summary
└── documents/          # Test documents
    └── xyz.pdf
```

## 🔬 Fusion Strategies

### 1. Early Fusion
- **Approach**: Concatenates text and image embeddings before retrieval
- **Formula**: `[α·text_embedding || β·image_embedding]`
- **Advantages**: Joint semantic space, efficient single-pass retrieval
- **Port**: 8001

### 2. Late Fusion  
- **Approach**: Separate text and image retrieval, then score combination
- **Formula**: `S = w_text × S_text + w_image × S_image`
- **Advantages**: Modular, interpretable component scores
- **Port**: 8002

### 3. Hybrid Fusion
- **Approach**: Combines both early and late fusion scores
- **Formula**: `S = (1-λ)×S_early + λ×S_late`
- **Advantages**: Balances benefits of both approaches
- **Port**: 8003

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Navigate to evaluation directory
cd "s:\Multimodal Project\Evalution"

# Set up environment variables
copy .env.example .env
# Edit .env with your API keys and configurations
```

### 2. Start Model Server

```bash
# Terminal 1: Common model server (port 9000)
cd common
python -m uvicorn model_server:app --host 0.0.0.0 --port 9000
```

### 3. Start Fusion Servers

```bash
# Terminal 2: Early Fusion (port 8001)
cd early
python -m uvicorn main_earlyfusion:app --host 0.0.0.0 --port 8001

# Terminal 3: Late Fusion (port 8002)  
cd late
python -m uvicorn main_latefusion:app --host 0.0.0.0 --port 8002

# Terminal 4: Hybrid Fusion (port 8003)
cd hybrid
python -m uvicorn main_hybridfusion:app --host 0.0.0.0 --port 8003
```

### 4. Run Evaluation

```bash
# Terminal 5: Run evaluation pipeline
cd eval
python run_eval.py --queries queries.csv --output results.csv
```

## 📊 Evaluation Pipeline

### Metrics

| Metric | Description | Use Case |
|--------|-------------|----------|
| **EM** | Exact Match | Text answer precision |
| **F1** | F1 Score | Text answer quality |
| **Num_Acc@tol** | Numeric Accuracy | Numerical answer precision |
| **Num_MAE** | Mean Absolute Error | Numerical deviation |
| **Num_RMSE** | Root Mean Square Error | Numerical error magnitude |
| **Recall@5/10** | Recall at K | Retrieval effectiveness |
| **MRR** | Mean Reciprocal Rank | Ranking quality |
| **Confidence** | Average confidence | System certainty |
| **Latency** | Response time (ms) | Performance speed |

### Question Types

1. **Numeric Questions**: Quantitative queries requiring precise numerical answers
   ```
   "How many total orders were delivered?" → 10297
   "What is the total revenue generated?" → 1845863.74
   ```

2. **Text Questions**: Qualitative queries requiring descriptive answers
   ```
   "Which technology was chosen for the dashboard frontend and why?"
   "What operational gaps were identified?"
   ```

### Evaluation Process

1. **Document Loading**: Loads test documents (PDF, DOCX, images)
2. **Question Processing**: Parses query CSV with questions and ground truth
3. **System Querying**: Sends questions to each fusion system
4. **Answer Evaluation**: Compares responses against ground truth
5. **Metric Calculation**: Computes comprehensive performance metrics
6. **Result Export**: Saves detailed results and summary statistics

## ⚙️ Configuration

### Environment Variables

```bash
# Model Server
MODEL_SERVER_URL=http://localhost:9000
COHERE_API_KEY=your_cohere_api_key_here
COHERE_MODEL=command-r-plus

# Early Fusion Weights
EFUSION_ALPHA_TXT=1.0      # Text embedding weight
EFUSION_BETA_IMG=0.7       # Image embedding weight  
EFUSION_BETA_Q=0.5         # Query image weight
EFUSION_K_FAISS=48         # FAISS candidates
EFUSION_TOP_CTX=5          # Top contexts for generation

# Late Fusion Weights
LFUSION_W_TEXT=0.7         # Text retrieval weight
LFUSION_W_IMAGE=0.3        # Image retrieval weight
LFUSION_K_RET=64           # Retrieval pool size

# Hybrid Fusion  
HFUSION_LAMBDA=0.5         # Early vs Late blend (0=early, 1=late)
HFUSION_ALPHA_TXT=1.0      # Early text weight
HFUSION_BETA_IMG=0.7       # Early image weight
HFUSION_W_TEXT=0.7         # Late text weight
HFUSION_W_IMAGE=0.3        # Late image weight

# Document Processing
CHUNK_WORDS=300            # Text chunk size
CHUNK_OVERLAP=50           # Chunk overlap
EFUSION_ENRICH_OCR=0       # Enable OCR enrichment (0/1)

# Generation
MAX_ANSWER_TOK=256         # Maximum answer tokens
TIMEOUT_SEC=120            # Request timeout
```

### Tolerance Settings

```python
REL_TOL = 0.05    # Relative tolerance (5%) for numeric answers
ABS_TOL = 1e-6    # Absolute tolerance for numeric precision
```

## 📈 Results Analysis

### Performance Summary

Current benchmark results on test dataset:

| System | Confidence | Latency (ms) | Numeric Accuracy | Status |
|--------|------------|--------------|------------------|---------|
| Early Fusion | 0.383 | 41,669 | 0.0% | ⚡ Fastest |
| Late Fusion | 0.369 | 105,626 | 0.0% | 🎯 Balanced |
| Hybrid Fusion | 0.376 | 168,087 | 0.0% | 🔄 Complex |

### Visualization

The evaluation generates:
- `fusion_comparison.png`: Performance comparison chart
- `results.csv`: Detailed per-question results
- `summary.csv`: Aggregate performance metrics

## 🛠️ Dependencies

### Core Requirements
```
fastapi>=0.68.0
uvicorn[standard]>=0.15.0
numpy>=1.21.0
pandas>=1.3.0
pydantic>=1.8.0
python-dotenv>=0.19.0
```

### Optional Dependencies  
```
PyMuPDF>=1.20.0        # PDF processing
python-docx>=0.8.11    # DOCX support
Pillow>=8.3.0          # Image processing  
faiss-cpu>=1.7.0       # Vector similarity search
cohere>=4.0.0          # Language model API
```

### AI/ML Stack
```
torch>=1.9.0
torchvision>=0.10.0
transformers>=4.11.0
sentence-transformers>=2.0.0
```

## 🌐 API Endpoints

### Common Endpoints (All Systems)

```http
POST /load_document
Content-Type: application/json
{
  "doc_path": "path/to/document.pdf"
}
```

```http  
POST /ask
Content-Type: application/json
{
  "question": "What is the total revenue?",
  "max_tokens": 256
}
```

```http
GET /health
# Returns system status
```

### Response Format

```json
{
  "answer": "The total revenue is $1,845,863.74",
  "confidence": 0.89,
  "evidence": [
    {
      "text": "Revenue summary table...",
      "page": 13,
      "score": 0.92
    }
  ],
  "processing_time": 2.45,
  "fusion_type": "early"
}
```

## 🔍 Usage Examples

### Running Individual System Tests

```python
import requests

# Test Early Fusion
response = requests.post(
    "http://localhost:8001/ask",
    json={"question": "What is the average order value?"}
)
print(response.json())
```

### Custom Evaluation Script

```python
from eval.run_eval import evaluate_system

results = evaluate_system(
    system_url="http://localhost:8001",
    queries_file="custom_queries.csv",
    timeout=60
)
```

## 📝 Adding New Test Cases

1. **Edit queries.csv**:
   ```csv
   qid,doc_path,question,answer_text,answer_numeric,answer_page,answer_type
   Q11,documents/new_doc.pdf,New question?,Expected answer,123.45,5,numeric
   ```

2. **Run evaluation**:
   ```bash
   python run_eval.py --queries queries.csv --output new_results.csv
   ```

## 🐛 Troubleshooting

### Common Issues

1. **Server Connection Errors**
   - Ensure all servers are running on correct ports
   - Check firewall settings
   - Verify environment variable configurations

2. **Document Loading Failures**
   - Check file paths and permissions
   - Verify PyMuPDF installation for PDF support
   - Ensure document format compatibility

3. **Low Accuracy Scores**
   - Adjust fusion weights in environment variables
   - Increase retrieval pool sizes (K_FAISS, K_RET)
   - Check ground truth answer formatting

4. **High Latency**
   - Reduce chunk sizes and retrieval pools
   - Enable caching in model server
   - Consider GPU acceleration

## 📚 Research Context

This evaluation framework supports research in:

- **Multimodal Information Retrieval**: Comparing fusion strategies
- **Document AI**: Understanding multimodal document processing
- **Question Answering**: Evaluating numeric vs. textual QA performance
- **Retrieval-Augmented Generation**: Optimizing retrieval for generation

## 🤝 Contributing

1. **Adding New Fusion Methods**: Create new directory with FastAPI server
2. **Extending Metrics**: Modify `run_eval.py` evaluation functions
3. **New Document Types**: Extend `utils.py` loading functions
4. **Custom Datasets**: Follow CSV format in `queries.csv`

---

**📧 Support**: For issues or questions, check the main project documentation or create an issue in the repository.

**🔄 Last Updated**: September 2025