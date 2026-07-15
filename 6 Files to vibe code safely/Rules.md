# AegisEye — Project Rules

**Version:** 1.0 | **Date:** July 2026

These rules are non-negotiable for the entire team. Violating them wastes everyone's time.

---

## 1. Git Rules

- **Never push to `main` directly.** Always create a feature branch (`feature/severity-engine`, `fix/camera-crash`), push it, and open a Pull Request. At least one other team member must review before merging.
- **Never commit these to the repo:** model weight files (`.pt`, `.pth`, `.h5`, `.onnx`), datasets (`.zip`, `/datasets/`, image folders), API keys/secrets (`.env`, `kaggle.json`), `__pycache__/`, `.ipynb_checkpoints/`, `node_modules/`.
- **Commit messages must be meaningful.** Bad: "fix stuff", "update". Good: "add optical flow speed estimation to severity engine", "fix CUDA OOM by reducing batch size to 8".
- **Pull before you push.** Always `git pull origin main` before starting work. Merge conflicts from stale branches waste hours.
- **One feature per branch.** Don't mix unrelated changes in the same branch.

## 2. Data & Model Rules

- **Never train locally.** Your laptops don't have GPUs. All training happens on Google Colab or Kaggle Notebooks.
- **Save checkpoints every 10 epochs** to Google Drive: `model.save('/content/drive/MyDrive/aegiseye/checkpoints/epoch_XX.pt')`. Losing 6 hours of training to a Colab disconnect is entirely preventable.
- **Keep a training log.** For every training run, record: date, model variant, dataset used, hyperparameters (epochs, batch size, learning rate, image size), final accuracy/mAP, and the checkpoint file name. Use a shared Google Sheet.
- **Never use unlicensed data in your thesis.** Check the license of every dataset before including it. Stick to datasets with open/academic licenses (CC-BY, Apache, MIT, or explicitly "free for research").
- **Dataset splits are sacred.** Once you split data into train/val/test, never leak test data into training. The test set is only touched once, at the very end, for your final reported numbers.
- **Model weights live on Google Drive, not GitHub.** Share the Drive link in the README.

## 3. Code Rules

- **Use a shared output format.** Every detection model must return this exact structure so backend/frontend can build against it before the model is done:

```python
{
    "accident_detected": bool,
    "confidence": float,           # 0.0 to 1.0
    "vehicles": [
        {"type": str, "bbox": [x1, y1, x2, y2], "confidence": float}
    ],
    "severity_score": float,       # 1.0 to 10.0
    "frame_timestamp": str,        # ISO 8601
    "camera_id": str
}
```

- **Requirements file stays current.** If you install a new package, add it to `requirements.txt` immediately: `pip freeze > requirements.txt`.
- **No hardcoded paths.** Use environment variables (`.env` file) or config files for file paths, API keys, camera URLs. Never write `"/home/abubakar/Desktop/model.pt"` in code.
- **No hardcoded API keys.** Use `.env` files loaded with `python-dotenv`. The `.env` file is in `.gitignore`.
- **Write docstrings.** Every function needs a one-line description of what it does. You'll thank yourself during documentation.

## 4. Communication Rules

- **Daily async standup** in the group chat: What did you do today? What will you do tomorrow? Are you stuck?
- **Weekly sync call** (30 min max): Demo progress, discuss blockers, plan next week.
- **If you're stuck for more than 2 hours, ask for help.** Don't waste a day being silently stuck.
- **Update the Trello/Notion board** when you start and finish a task. If it's not on the board, it didn't happen.

## 5. Documentation Rules

- **Document as you build.** Don't leave all documentation for the last week. Write a paragraph about each module as you finish it.
- **Screenshots and diagrams go in `/docs/`.** When you get something working, screenshot it. These go straight into your thesis.
- **Keep a decision log.** When you make a non-obvious choice (e.g., "we chose YOLOv8m over YOLOv8x because..."), write it down. Your supervisor will ask why, and you'll forget.

## 6. Testing Rules

- **Never demo untested code.** Before any milestone submission, test the full pipeline end-to-end on at least 3 different video clips.
- **Keep a test video folder** with known-good clips: 2 clips with clear accidents, 2 clips with normal traffic, 1 clip with a local vehicle accident.
- **False positives are better than missed accidents** for a safety system. Tune confidence thresholds accordingly (start at 0.5, adjust based on confusion matrix).

## 7. Deadline Rules

- **Internal deadlines are 3 days before real deadlines.** If the 30% submission is December 15, your internal deadline is December 12.
- **The person who finishes early helps someone who's behind.** This is a team project.
- **If a milestone is at risk, escalate to the supervisor early.** Don't wait until the day before.

## 8. Security & Privacy Rules

- **Never store continuous CCTV footage.** Only the 10-second blackbox clips are retained.
- **Blur faces/plates in any demo video** if using real footage. Use OpenCV: `cv2.GaussianBlur(face_region, (99, 99), 30)`.
- **API keys never appear in code, notebooks, screenshots, or presentations.**
