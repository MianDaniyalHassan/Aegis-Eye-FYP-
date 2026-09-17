# AegisEye Project Memory

## Project identity

- Project: **AegisEye**.
- Type: Product-based Final Year Project (FYP).
- Institution: Department of Computer Science & IT, The University of Lahore.
- Supervisor: Sir Majid Hussain.
- Team: Muhammad Abu Bakar (70149605), Mian Daniyal Hassan (70150006), and Hammad-Ur-Rehman (70138719).
- Core purpose: CCTV/video-based road-accident detection, severity estimation, evidence preservation, reporting, and email alerting.

## Conversation decisions

1. The GitHub repositories were cloned/read locally:
   - Backend branch: `Aegis-Eye-Complete-Code-Backend-Version#1 -By-Daniyal`.
   - Frontend branch: `Hammad's-Frontend-Version-1` / local frontend checkout.
2. The supplied chapters, template, notebooks, repositories, email instructions, and screenshots were treated as the factual project sources.
3. Unsupported claims were removed or qualified. In particular:
   - No universal 12 FPS claim.
   - No unsupported “2–4× faster” ONNX claim.
   - The 300-frame buffer is frame-based; it is approximately 10 seconds only near 30 FPS.
   - The severity “vehicle bonus” refers to detected vehicle types/bonus logic, not a guaranteed physical vehicle count.
   - The frontend screenshots visibly show Demo Mode and simulated data; they do not prove complete live backend integration.
4. The official template requires the project front matter and Chapters 1–5, including Dedication, Acknowledgement, Abstract, Area of the Project, Acronyms and Abbreviations, requirements, design, implementation, and evidence.

## Implemented backend facts

- Model A: YOLO11m binary accident detector.
- Model B: YOLO11m vehicle classifier with configured local vehicle classes.
- Pipeline: capture/reader, AI/inference, and display/playback stages connected through bounded queues.
- Frame processing: the configured workflow evaluates every 15th frame.
- Severity: Farneback optical flow plus accident confidence, motion magnitude, and vehicle-type bonus; thresholds are Low below 0.35, Medium 0.35–0.59, and High at least 0.60.
- Evidence: rolling frame buffer, H.264/MP4 blackbox export through FFmpeg, event JSON/annotated export, PDF incident report, and HTML email alert through Gmail SMTP over SSL port 465.
- API: FastAPI/Uvicorn endpoints for incident listing and clip/report retrieval; current incident records are held in memory.
- Camera setup: implemented GUI supports camera metadata such as name, address, latitude, and longitude and can save camera metadata.
- Current location limitation: the alert/report configuration currently displays the University of Lahore as the accident location. Camera-specific coordinates are supported in camera metadata but are not yet used as the live alert destination.
- Multi-camera: videos can be preprocessed individually and then played in a synchronized grid of up to four inputs; this is not equivalent to simultaneous live YOLO inference on four streams.

## Implemented frontend facts

- React 18.2, TypeScript 5.2, Vite 5.1, Tailwind CSS 3.4.
- TanStack React Query 5.17, Zustand 4.5, Recharts 2.10, React Router DOM 6.22.
- Framer Motion 11.0, Lucide React 0.323, Radix UI packages, and related utilities.
- Pages: Dashboard, Live Cameras, Incidents, Analytics, and Settings.
- Demo Mode is enabled in the supplied screenshots. The interface itself exposes a configurable FastAPI base URL and expected incident/clip/report endpoints.

## Model evidence

- Model A verified metrics: 34,621 training images, 4,113 validation images, 5,298 validation instances; precision 81.2%, recall 84.8%, mAP50 85.9%, mAP50-95 70.1%; 30 epochs; approximately 6.281 hours; Python 3.12.13, PyTorch 2.10.0+cu128, Ultralytics 8.4.100, dual Tesla T4.
- Model B final-session evidence: 3,151 training images, 398 validation images, 396 test images; precision 92.9%, recall 91.3%, mAP50 95.8%, mAP50-95 75.3%; 30 epochs; approximately 0.740 hours; Ultralytics 8.4.101. The configured eight-class label list contains e-rickshaw, but the final data/evaluation had no e-rickshaw boxes, so the reported evaluation covered seven active classes.

## Documents created or revised

- `AegisEye_FYP_FrontMatter_Revised.docx`: completed Dedication, Acknowledgement, Abstract, Area of the Project, and Acronyms and Abbreviations.
- `AegisEye_FYP_Chapter3_RequirementsAnalysis_Revised.docx`: added camera attachment/registration and camera-location requirements; documented current University of Lahore alert/report location; renumbered ONNX preference to FR-16.
- `AegisEye_FYP_Chapter5_Implementation_Revised.docx`: added repository-accurate technology stack, modules, implementation explanation, and labelled screenshot figures.
- Existing source documents remain available separately and were not destructively overwritten.

## Diagram set

The editable Draw.io set contains ten diagrams corresponding to the solved Chapters 3–4 and the official template’s required diagram categories:

- Chapter 3: system-level use case and FR-01 focused use case.
- Chapter 4: system architecture, entity relationship, class/module, sequence, activity, DFD Level-0, DFD Level-1, and DFD Level-2 severity expansion.

No separate solved Chapter 2 conceptual-model diagram was present in the supplied Chapter 2 document, so no invented Chapter 2 diagram was created.
