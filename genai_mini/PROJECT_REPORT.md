\# HEALTH EDUCATION TEXT AND IMAGE GENERATION ASSISTANT



\## 1. Introduction



This project develops an experimental AI-based Health Education Text and Image Generation Assistant. It combines natural language processing, deep learning, image generation experiments, and a Gradio interface.



\## 2. Objectives



\- Collect and prepare health education text.

\- Fine-tune GPT-2 for health education text generation.

\- Use BERT for sentence similarity analysis.

\- Experiment with FC-GAN, conditional DCGAN, VAE, and Stable Diffusion.

\- Train and evaluate a CNN using DermaMNIST.

\- Integrate text generation and educational image display using Gradio.



\## 3. Dataset Preparation



\### Health Education Corpus



\- Original sentences: 59

\- MedlinePlus summaries collected: 237

\- Unique extracted sentences: 5,463

\- Combined corpus: 5,522 sentences



Dataset split:

\- Training: 4,417

\- Validation: 552

\- Testing: 553



\### DermaMNIST



\- Training images: 7,007

\- Validation images: 1,003

\- Testing images: 2,005

\- Total images: 10,015

\- Number of classes: 7

\- Original image size: 28 × 28 RGB

\- Preprocessed image size: 64 × 64 RGB



\## 4. Text Processing and Generation



\### Tokenizer Comparison



GPT-2 BPE:

\- Vocabulary size: 50,257

\- Total tokens: 79,276

\- Average tokens per sentence: 17.95



BERT WordPiece:

\- Vocabulary size: 30,522

\- Total tokens: 80,930

\- Average tokens per sentence: 18.32



\### GPT-2 Fine-Tuning



\- Training samples: 100

\- Epochs: 1

\- Training loss: 3.4134

\- Validation loss: 3.1157



The trained model was saved in outputs/gpt2\_health\_model.



\### BERT Analysis



BERT was used to generate sentence embeddings and calculate cosine similarity. Results were saved in outputs/bert\_similarity\_results.csv.



Similarity scores indicate embedding relatedness, not medical equivalence or factual correctness.



\## 5. Image Generation Experiments



\### FC-GAN



The FC-GAN was trained for two epochs using a small preprocessed image batch.



\### Conditional DCGAN



The conditional DCGAN was trained for one epoch using up to 320 images.



\### Variational Autoencoder



The VAE was trained for one epoch using up to 640 images.



\### Stable Diffusion



A full Stable Diffusion 1.5 download was attempted but failed repeatedly because the remote connection was reset.



A tiny Stable Diffusion pipeline was successfully loaded and tested. Its output was noisy and unsuitable for educational presentation.



The Gradio application therefore displays a separate educational skin-layers illustration.



\## 6. CNN Classification



Two CNN experiments were performed on DermaMNIST.



| Metric | Original CNN | Class-weighted CNN |

|---|---:|---:|

| Epochs | 2 | 5 |

| Test accuracy | 66.88% | 46.03% |

| Balanced accuracy | Not calculated | 40.90% |

| Macro F1-score | Approximately 0.11 | 0.27 |



The original model predominantly predicted the majority class. Class weighting improved minority-class recognition and macro F1-score, but reduced overall accuracy.



These results demonstrate the effect of class imbalance on classification performance.



\## 7. Gradio Application



The Gradio application integrates:

1\. GPT-2 health education text generation.

2\. Display of an educational skin-layers diagram.

3\. A medical disclaimer.



The application is intended for academic demonstration.



\## 8. Limitations



\- GPT-2 training used a small experimental sample.

\- Generated text may contain errors.

\- GAN and VAE training configurations were limited.

\- Full Stable Diffusion 1.5 integration was not completed.

\- CNN classification performance remains limited.

\- The educational illustration is not a validated medical reference.



\## 9. Conclusion



The project demonstrates the integration of natural language processing, generative models, image classification, and a Gradio interface for an experimental health education application.



Further work should improve model training, image generation quality, classification performance, and medical-content validation.



\## 10. Future Scope



\- Train GPT-2 with a larger dataset and more epochs.

\- Improve CNN performance using data augmentation and balanced sampling.

\- Experiment with larger image-generation models.

\- Add reliable medical information retrieval and citations.

\- Conduct application usability testing.



\## Disclaimer



This application is an academic demonstration. Generated content may be inaccurate and must not be used for medical diagnosis, treatment, or clinical decision-making.

