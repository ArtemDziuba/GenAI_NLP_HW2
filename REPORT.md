# Ukrainian grammatical error correction

## Baseline / qwen35_baseline.ipynb

Given qwen_lora notebook was used as a base for qwen35_baseline. The main change comes from using predownloaded Qwen3.5-4B (Q4_K_M) model with Ollama. This was done to increase train and inference speed having more control over the runs. With locally downloaded Ollama GGUF weights and with Unsloth that handles adapter training, while llama.cpp’s CUDA backend accelerates inference through `native_gec.py`, developed with Codex assistance the 1 document validation/test time was lowered from on average average ~100 seconds down to ~5 seconds, lowering time for one baseline run complete with created submission to ~1 hour.

The main training hyperparameters were unchanged, but due to use of Unsloth the `dropout` parameter was set to 0 for optimization.

| Run | Learning rate | Rank | Alpha | Epochs | Token limit | Weight decay | Validation F1 | Test F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| qwen_baseline | 2e-4 | 16 | 32 | 1 | 1024 | 0 | 0.56938 | 0.55303 |

## Experiment 01 / mamay_baseline.ipynb

The first experiment was aimed at testing wether Ukrainian LLM performs better on Ukrainian texts. Using the same set of parameters MamayLM-Gemma-3-4B was tested.

Mamay achieved higher validation F1 (0.60697 versus 0.56938), but lower test F1 (0.54757 versus 0.55303), so subsequent experiments used Qwen. This result is competitive, but having bad previous experience with Mamay, the model was dropped in favor of continuing with Qwen.

| Run | Learning rate | Rank | Alpha | Epochs | Token limit | Weight decay | Validation F1 | Test F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| mamay_baseline | 2e-4 | 16 | 32 | 1 | 1024 | 0 | 0.60697 | 0.54757 |

## Experiment 02 / qwen35_experiments.ipynb

Having finilized the model that will be used, it was decided to run a grid search of parameters.

| Run | Learning rate | Rank | Alpha | Epochs | Token limit | Weight decay | Validation F1 | Test F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 00 | 2e-4 | 16 | 32 | 1 | 1024 | 0 | 0.56938 | 0.55303 |
| 01 | 1e-4 | 16 | 32 | 1 | 1024 | 0 | 0.56104 | -- |
| 02 | 5e-5 | 16 | 32 | 1 | 1024 | 0 | 0.54430 | -- |
| 03 | 2e-4 | 16 | 32 | 2 | 1024 | 0 | 0.58963 | -- |
| 04 | 1e-4 | 16 | 32 | 2 | 1024 | 0 | 0.59546 | 0.55617 |
| 05 | 5e-5 | 16 | 32 | 2 | 1024 | 0 | 0.57214 | -- |
| 06 | 2e-4 | 32 | 64 | 1 | 1024 | 0 | 0.57946 | -- |
| 07 | 1e-4 | 32 | 64 | 1 | 1024 | 0 | 0.56618 | -- |
| 08 | 2e-4 | 32 | 64 | 2 | 1024 | 0 | **0.59822** | 0.55430 |
| 09 | 1e-4 | 32 | 64 | 2 | 1024 | 0 | 0.59130 | -- |
| 10 | 1e-4 | 16 | 32 | 1 | 1536 | 0 | 0.55488 | -- |
| 11 | 1e-4 | 16 | 32 | 2 | 1024 | 0.01 | 0.59241 | **0.56044** |

Initially, main intention was to use only the best model, but resulting scores were too close, so top 3 models results were pushed to Kaggle, which was the right call.

Top 3 models are from runs 08, 04, and 11, having validation F1 scores ranked respectively. Hovewer, the test scores came back inverted, being the third model showed better results that the first.

Models 04 and 11 differ only introducing weight decay which improved performance, both models use leaarning rate half of baseline. Model 08 used original learning rate with a larger adapter, which worked on validation set, but it did not generalize well on test set.

## Experiment 03.1 / qwen35_04_no_limit.ipynb

This experiment meant to take the best model from run 11, but due to a mistake, which was not noticed at time, the model used was from run 04. Models differ only in weight decay (0 for 04 and 0.01 for 11).

The experiment itself is to remove input token limit, which appeared to be worsening model results as it was discussed in group meeting.

Validation F1 showed an improvement, jumping to 0.61210, test F1 jumped 0.56140, which is not far aheead of previous best model being run 11, but it showed great improvemnt over the limited 04 run.

## Experiment 03.2 / qwen35_11_no_limit_5epochs.ipynb

Seeing good results from mistaken run - the hypotesis was supported. For the final experiment it was decided to increase training budget to 5 epochs and use actual best model from run 11.

| Epoch | F1 | Precision | Recall | TP | FP | FN | Test F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2 | 0.61133 | 0.71730 | 0.53264 | 1020 | 402 | 895 | **0.58834** |
| 3 | 0.60962 | 0.72414 | 0.52637 | 1008 | 384 | 907 | 0.57090 |
| 4 | 0.58891 | 0.69636 | 0.51018 | 977 | 426 | 938 | -- |
| 5 | 0.58396 | 0.68741 | 0.50757 | 972 | 442 | 943 | -- |

Training loss continued to decrease while validation F1 declined after epoch 2, suggesting that the model overfits to the training data.

Epoch 2 was selected as the best, and epoch 3 as competitive. Pushing them to Kaggle highlited that. Epoch 2 is the best result at 0.58834, and epoch 3 is second best at 0.57090.