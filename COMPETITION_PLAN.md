# AMIA Public Challenge 2026 - Planning Document

## Competition Overview
**Objective:** Automatically localize and classify 14 types of thoracic abnormalities from chest radiographs (X-rays)

**Deadline:** 17 days remaining (ends ~June 14, 2026)

**Dataset Source:** VinDr-CXR (subset based on VinBigData Chest X-ray Challenge)
- Total annotated scans: 15,000
- Training images: 8,573
- Test images: 6,427
- Train CSV rows: 45,925
- Test CSV rows: 21,989

---

## Evaluation Metric
**PASCAL VOC 2010 mAP @ IoU > 0.4**
- Standard object detection metric
- Mean Average Precision across all classes
- Intersection over Union threshold: 0.4

---

## Submission Format
```
image_id,PredictionString
004f33259ee4aef671c2b95d54e4be68,14 1 0 0 1 1
004f33259ee4aef671c2b95d54e4be69,11 0.5 100 100 200 200 13 0.7 10 10 20 20
```

**Format Details:**
- Each row: image_id, predictions
- Predictions: `class_id confidence xmin ymin xmax ymax` (space-separated)
- Multiple predictions per image supported
- "No finding" class = 14 (confidence 1.0, bounding box 0 0 1 1)
- Coordinates: xmin ymin xmax ymax (pixel units)

---

## Key Tasks

### 1. Data Exploration & Understanding
- [ ] Download competition data
- [ ] Explore train/test CSV structure
- [ ] Analyze class distribution (14 abnormality types)
- [ ] Inspect image samples and annotations
- [ ] Check for data imbalance and missing values
- [ ] Understand bounding box format

### 2. Baseline Model Development
- [ ] Select object detection framework (YOLOv5/v8, Faster R-CNN, RetinaNet, EfficientDet)
- [ ] Implement basic training pipeline
- [ ] Create validation/metrics evaluation
- [ ] Generate baseline submission

### 3. Data Preprocessing
- [ ] Image standardization and normalization
- [ ] Augmentation strategy (rotations, flips, brightness, etc.)
- [ ] Handle class imbalance if present
- [ ] Train/validation split strategy

### 4. Model Optimization
- [ ] Hyperparameter tuning
- [ ] Ensemble methods (if beneficial)
- [ ] Cross-validation
- [ ] Loss function optimization

### 5. Evaluation & Submission
- [ ] Local mAP calculation/verification
- [ ] Submission file generation
- [ ] Leaderboard tracking
- [ ] Iterative improvements

---

## Approach Strategy

### Phase 1: Foundation (Days 1-5)
1. Download and explore data
2. Understand data format and annotations
3. Set up training pipeline with baseline model
4. Generate first submission (benchmark)

### Phase 2: Optimization (Days 6-12)
1. Experiment with different architectures
2. Fine-tune hyperparameters
3. Implement augmentation strategies
4. Evaluate ensemble approaches

### Phase 3: Polish (Days 13-17)
1. Optimize best-performing model
2. Generate final submission
3. Final leaderboard checks

---

## Model Architecture Options

### Option 1: YOLOv8 (Recommended - Fast & Effective)
- Pre-trained on COCO, fine-tune on medical images
- Good balance of speed and accuracy
- Extensive community support

### Option 2: Faster R-CNN / RetinaNet
- High accuracy for object detection
- Better for small objects
- More computationally expensive

### Option 3: EfficientDet
- Efficient scaling
- Good for limited compute
- Strong baseline performance

---

## Key Considerations for Medical Images

- **Class Imbalance:** Some abnormalities may be rare
- **Small Objects:** Some abnormalities may be small in bounding box
- **Spatial Context:** Position in chest X-ray matters
- **No Finding Class:** Significant portion of images may have no abnormalities

---

## Success Criteria

- [ ] Baseline submission: Day 5
- [ ] mAP > 0.40: Day 10
- [ ] Top 50% leaderboard: Day 15
- [ ] Final submission: Day 17

---

## Notes & Learnings
(To be updated as competition progresses)

---

## Useful Resources
- Paper: "VinDr-CXR: An open dataset of chest X-rays with radiologist's annotations"
- Original Challenge: VinBigData Chest X-ray Abnormalities Detection
