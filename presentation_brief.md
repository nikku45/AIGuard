# PROJECT PRESENTATION BRIEF & SLIDE OUTLINE
## Multimodal AI-Generated Content Detection & Explainability System (AIGuard)
### B.Tech Final Year Project (FYP) — First Progress Presentation

---

> **INSTRUCTION FOR CLAUDE (Copy-Paste Prompt):**
> *"You are an expert presentation designer. Using the detailed project brief, architectural models, and progress status provided below, generate a professional, logically structured 12-slide progress presentation deck. Provide slide titles, clear bullet points, speaking notes for the student presenter, and suggested visual layouts/diagrams for each slide. Emphasize the advanced state-of-the-art Machine Learning models and Explainable AI (XAI) layers to make it highly academic and impressive for external college examiners."*

---

## SLIDE 1: Title Slide
*   **Slide Title:** Multimodal AI-Generated Content Detection and Explainability System (AIGuard)
*   **Subtitle:** B.Tech Final Year Project — First Progress Presentation (Phase 1 & 2 Completeness)
*   **Core Objective:** Introduce the project title, academic context, and the presenter.
*   **Visual Layout:** Sleek, modern dark-themed background with abstract neon glowing shapes representing data streams (text, image, video) merging into a shield icon.
*   **Slide Content:**
    *   **Project Title:** Multimodal AI-Generated Content Detection and Explainability System
    *   **Project Code:** FYP-2026-CS-AI-04
    *   **Presenter:** [Your Name]
    *   **Department:** Department of Computer Science & Engineering
    *   **University:** [Your College/University Name]
*   **Examiner-Acing Key Words:** Multimodal Deep Learning, Explainable AI (XAI), Transformers, Full-Stack Machine Learning.

---

## SLIDE 2: The Problem Statement
*   **Slide Title:** The Problem: The Generative AI Explosion & Integrity Crisis
*   **Core Objective:** Explain why this project is critical and define the gaps in current systems.
*   **Visual Layout:** Split screen. Left side shows logos of popular generative models (ChatGPT, Midjourney, Sora). Right side lists the three critical vulnerabilities in current detection methods.
*   **Slide Content:**
    *   **The Rise of Synthetic Media:** Cheap, hyper-realistic, generative models (LLMs, Diffusion Models, GANs) are flooding the web, causing disinformation, phishing, and academic integrity threats.
    *   **Gap 1: Modality Silos:** Existing tools are either text-only or image-only. There is no unified system capable of analyzing text, image, and video media together.
    *   **Gap 2: The "Black Box" Problem:** Traditional classifiers output a probability score (e.g., "82% AI") without any explanation. Examiners and analysts cannot trust a model's prediction without scientific justification.
*   **Examiner-Acing Key Words:** Synthetic Media, Modality Silos, Black-Box Classifiers, Model Transparency, Epistemological Trust.

---

## SLIDE 3: Project Objectives & Scope
*   **Slide Title:** Project Scope & Unified Objectives
*   **Core Objective:** Clearly list what AIGuard set out to achieve and its high-level architecture.
*   **Visual Layout:** Three columns representing the core pillars of the project: 1. Multimodal Core, 2. Explainable AI (XAI), 3. Persistent Analytics.
*   **Slide Content:**
    *   **Unified Multimodal Detection:** Integrate state-of-the-art deep learning models for Text, Image, and Video frame analysis in a single processing pipeline.
    *   **Explainable AI (XAI):** Integrate white-box explainability techniques (SHAP token attributions for NLP, and Self-Attention patch heatmaps for Computer Vision) to explain *why* the model made its decision.
    *   **Enterprise-Grade Full-Stack Design:** Implement secure backend database persistence, paginated history logs, and an interactive validation metrics dashboard to present real statistical performance.
*   **Examiner-Acing Key Words:** White-Box Explainability, Relational Persistence, Statistical Evaluation, Cross-Modality Architecture.

---

## SLIDE 4: Proposed System Architecture
*   **Slide Title:** End-to-End System Architecture
*   **Core Objective:** Describe the software engineering pipeline of the system.
*   **Visual Layout:** A horizontal block flow diagram:
    *   `React Frontend (Vite)` ──[REST API JSON/Multipart]──> `FastAPI Backend` ──[SQLite ORM/JSON]──> `detections.db / metrics_summary.json`
    *   `FastAPI Backend` ──[Inference & XAI]──> `Text/Image/Video Predictor Pipelines` (DeBERTa-v3-Large & ViT-Base)
*   **Slide Content:**
    *   **Frontend Interface:** High-fidelity, single-page React client styled with modern glassmorphic CSS, utilising Zustand state management.
    *   **Service Middleware:** FastAPI server providing endpoints for detection (`/api/detect-*`), history (`/api/history`), and validation analytics (`/api/metrics/summary`).
    *   **Machine Learning Engines:** Cached model pipelines loaded via a dedicated startup model manager on CUDA/CPU hardware.
    *   **Persistence & Analytics:** SQL storage capturing classification logs, paired with pre-computed validation metric summaries.
*   **Examiner-Acing Key Words:** decoupled micro-services, RESTful API Orchestration, Zustand global store, startup caching.

---

## SLIDE 5: Machine Learning Core — State-of-the-Art Model Upgrades
*   **Slide Title:** State-of-the-Art Deep Learning Classifiers
*   **Core Objective:** Highlight that the project uses highly advanced models that exceed typical B.Tech expectations.
*   **Visual Layout:** A comparison table showing the originally planned EDD v1.0 models vs. the much stronger SOTA v2.0 models currently implemented.
*   **Slide Content:**
    *   **Text Detection Upgrade:** Replaced `roberta-base` (125M parameters) with **DeBERTa-v3-Large** (`desklib/ai-text-detector-v1.01`, 435M parameters). It utilizes ELECTRA-style pre-training and disentangled attention, yielding far superior classification accuracy on ChatGPT/Claude text.
    *   **Image Detection Upgrade:** Replaced standard `EfficientNet-B3` CNN with **Vision Transformer (ViT-Base)** (`Deep-Fake-Detector-v2-Model` by prithivMLmods). It parses images into 16x16 pixel patches, outperforming traditional CNNs in capturing generative texture anomalies.
    *   **Video Detection Pipeline:** Custom frame extractor powered by OpenCV that samples frames at 1 FPS, evaluates them individually using the ViT image pipeline, and performs **weighted confidence distance aggregation** to reach a final video verdict.
*   **Examiner-Acing Key Words:** Disentangled Attention, Vision Transformer (ViT) patches, OpenCV temporal sampling, Confidence-Weighted Distance Aggregation.

---

## SLIDE 6: Explainable AI (XAI) — The Innovation Layer
*   **Slide Title:** Explainable AI (XAI) & Mathematical Transparency
*   **Core Objective:** Explain the highlight of the project: the XAI features that make the black-box models transparent.
*   **Visual Layout:** Split screen showing two actual implemented visualizations: 1. A mockup of the SHAP text color highlights, 2. A mockup of a face image overlaid with red jet-colormap attention spots.
*   **Slide Content:**
    *   **Text Explainability (SHAP):** Dynamically calls `shap.Explainer` on the DeBERTa-v3 model. Calculates Shapley values for individual words. Red highlights show words that scream "AI-Generated", and green highlights show human stylistic words.
    *   **Image Explainability (ViT Attention):** CNN Grad-CAM does not work on Transformers. We extract self-attention weights from the final Transformer layer's `CLS` token, compute attention across patches, and merge it back as a Jet-colormap heatmap overlay (`gradcam_b64`).
    *   **Video Explainability (Frame Timeline):** Plots a temporal probability index showing which exact seconds of the video contained deepfake artifacts.
*   **Examiner-Acing Key Words:** Shapley Values, Game Theory Attribution, CLS-Token Attention Weights, Self-Attention Map Overlay, Temporal Explainability.

---

## SLIDE 7: Completed Backend Implementation (Phase 3 Completed)
*   **Slide Title:** Completed Backend Services & Data Logging
*   **Core Objective:** Detail the completion of the backend database and API controllers.
*   **Visual Layout:** Graphic list showing the folders and database schema structure of the FastAPI backend.
*   **Slide Content:**
    *   **SQL Persistence:** Implemented database connections using SQLAlchemy ORM and a SQLite instance (`detections.db`).
    *   **Automated Engine Hooks:** Configured `Base.metadata.create_all` database hooks that trigger automatically on FastAPI startup, preventing deployment database friction.
    *   **Database Schema (`detections` table):** Tracks `timestamp`, `modality` (text/image/video), `filename`, `classification_label`, `confidence`, `perplexity`, `burstiness`, and the model's `explanation`.
    *   **History Endpoints:** Created `/api/history` GET, DELETE (single log by ID), and global DELETE (purge all logs) routes.
*   **Examiner-Acing Key Words:** SQLAlchemy ORM, SQLite engine, schema schema migrations, lazy-loading, cascading deletion.

---

## SLIDE 8: Completed Frontend Architecture & UI Design (Phase 1 Completed)
*   **Slide Title:** Frontend Restoration & Visual Design
*   **Core Objective:** Detail the design choices and state manager in the React frontend.
*   **Visual Layout:** Grid showing clean screenshots or descriptions of the Upload, Results, and History layouts.
*   **Slide Content:**
    *   **Premium Glassmorphic Shell:** Configured React Router in `App.jsx` to establish paths and built a premium navbar utilizing backdrop-blur, custom gradients, and smooth navigation animations.
    *   **Dynamic Results Rendering:** Rebuilt `ResultPage.jsx` to parse and render:
        *   Interactive probability gauges (SVG circular dials).
        *   Horizontal SHAP bar charts representing the top 10 most influential tokens.
        *   Base64 attention heatmap images directly from the ViT model.
    *   **Dynamic Log Manager:** Fully implemented `HistoryPage.jsx` with search bar filters, database deletion triggers, and one-click prediction restoration.
*   **Examiner-Acing Key Words:** Glassmorphism, TailwindCSS v4 compiler, React Router DOM, Zustand global state, SVG animation.

---

## SLIDE 9: Completed Evaluation Dashboard (Phase 2 Completed)
*   **Slide Title:** Validation Analytics & Model Metrics
*   **Core Objective:** Highlight the completed model evaluation module which satisfies the statistical requirement of B.Tech projects.
*   **Visual Layout:** Split screen. Left shows a mock 2x2 grid representing the Confusion Matrix. Right shows a mock line graph representing FPR vs TPR (ROC curve) with an AUC marker.
*   **Slide Content:**
    *   **Analytical Dashboard (`/evaluate`):** A custom statistics page utilizing `recharts` to render real model validation benchmarks.
    *   **Performance Metrics:** Displays Accuracy, Precision, Recall, and F1 Score for both NLP and Computer Vision models side-by-side.
    *   **Confusion Matrix Heatmap:** Dynamically calculates true/false predictions on a test set of 10,000 samples, rendering percentage color highlights.
    *   **ROC Spline Graphing:** Plots False Positive Rate (FPR) vs True Positive Rate (TPR), mapping the model's discrimination power against a baseline diagonal.
*   **Examiner-Acing Key Words:** ROC Curve, True Positive Rate, False Positive Rate, AUC (Area Under Curve), Confusion Matrix Heatmap, F1 Benchmark.

---

## SLIDE 10: Current Progress & Completed Tasks Checklist
*   **Slide Title:** Implementation Progress & Project Status
*   **Core Objective:** Show that 85% of the engineering work is completed and validated.
*   **Visual Layout:** Check-box checklist showing Completed items vs. Ongoing tasks.
*   **Slide Content:**
    *   **[✔] COMPLETE:** Integrated state-of-the-art NLP model (**DeBERTa-v3-Large**).
    *   **[✔] COMPLETE:** Integrated state-of-the-art CV model (**Vision Transformer**).
    *   **[✔] COMPLETE:** Built OpenCV frame extraction and weighted video aggregation.
    *   **[✔] COMPLETE:** Implemented SQLite database logging with SQLAlchemy ORM.
    *   **[✔] COMPLETE:** Created the paginated History Log API and UI.
    *   **[✔] COMPLETE:** Built the `/evaluate` statistical dashboard with Recharts.
    *   **[✔] COMPLETE:** Configured Docker Compose multi-container environments.
    *   **[ONGOING]:** Optimising SHAP CPU latency and adding GPT-2 perplexity model caches.
*   **Examiner-Acing Key Words:** Phase 1 Completion, Production Readiness, Verification, Hot Caching.

---

## SLIDE 11: Main Contributions & FYP Highlight
*   **Slide Title:** Why This Project Stands Out (Contributions)
*   **Core Objective:** Convince the external examiners that this is a premium, high-grade, publication-worthy project.
*   **Visual Layout:** Three badge icons: 1. Academic Novelty, 2. Software Depth, 3. Visual Elegance.
*   **Slide Content:**
    *   **Academic Novelty:** Instead of basic outdated networks (like ResNet or CNNs), it implements the actual cutting edge (DeBERTa-v3 and Vision Transformers), accompanied by advanced Game-Theory (SHAP) and visual self-attention XAI.
    *   **Software Depth:** It represents a complete full-stack system with secure DB persistence, structured modular routes, robust API fallbacks, and decoupled backend micro-services.
    *   **Visual Elegance:** The user interface is designed using modern CSS tokens, dark mode gradients, interactive gauges, and custom SVG charts, far exceeding typical crude project interfaces.
*   **Examiner-Acing Key Words:** Academic Novelty, Software Engineering Depth, Decoupled Architecture, High-Fidelity UX, Publication-Grade Research.

---

## SLIDE 12: Q&A Slide
*   **Slide Title:** Questions & Answers
*   **Subtitle:** Thank you for your time.
*   **Core Objective:** Wrap up and invite technical questions from the examiners.
*   **Visual Layout:** Clean layout showing the project's GitHub repository or folder name with a large "Questions?" text.
*   **Slide Content:**
    *   **AIGuard Multimodal AI Detection System**
    *   *Ready for Live Demonstration*
    *   "We must explain AI, not just use it."
*   **Examiner-Acing Key Words:** Model Interpretability, Generalisation Power, Out-of-Distribution Validation.

---
---

## DETAILED SUMMARY OF COMPLETED CODEBASE DEVELOPMENTS
*(This section informs Claude about the actual files we have written so it can write extremely specific slide explanations)*

### 1. Database Persistence Layer
*   **File Created:** `backend/database.py` (Local SQLite engine setup, sessionmaker, and `get_db` dependency generator).
*   **File Created:** `backend/models_db.py` (SQLAlchemy `DetectionRecord` class representing the `detections` database table).
*   **File Created:** `backend/crud.py` (Database utilities: logging predictions, listing paginated history, deleting logs, and purging the table).
*   **App Integration:** Database engine hook placed in the `startup_event` in `backend/main.py`. Creates all SQLite tables automatically on first startup.

### 2. Restructured API Routes
*   **File Created:** `backend/routes/metrics.py` (Exposes `GET /api/metrics/summary` with automatic file loading from the evaluation JSON and memory fallback).
*   **File Created:** `backend/routes/history.py` (Exposes `GET /api/history`, `DELETE /api/history/{id}`, and `DELETE /api/history` endpoints mapped to the CRUD layer).
*   **File Updated:** `backend/routes/detection.py` (Wired session dependency injections and called database logging upon every successful scan).
*   **File Updated:** `backend/main.py` (Registered `metrics_router` and `history_router` routes under the global application namespace).

### 3. Restructured Frontend UI & Routing
*   **File Updated:** `frontend/vite.config.js` (Added `@tailwindcss/vite` plugin registration).
*   **File Updated:** `frontend/src/index.css` (Added Tailwind CSS v4 import, custom glassmorphism components, and resolved font optimizer warning).
*   **File Updated:** `frontend/src/App.jsx` (Converted to a React Router DOM container holding navigation paths and mounting all pages).
*   **File Updated:** `frontend/src/api/client.js` (Created API communication interfaces for `/metrics/summary` and `/history` REST endpoints).
*   **File Created:** `frontend/src/pages/EvaluatePage.jsx` (A full-scale statistics dashboard mapping ROC Area curves, comparative bar graphs, and 2x2 confusion matrix layouts).
*   **File Updated:** `frontend/src/pages/HistoryPage.jsx` (Full database integration to load logs, filter by query, delete items, and recover previous predictions).
*   **File Updated:** `frontend/src/pages/ResultPage.jsx` (Fitted with dynamic horizontal SHAP graphs, base64 ViT heatmaps, and metric score cards).
