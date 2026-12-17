# Deep Learning Practical — Viva Preparation

A practical-wise collection of viva questions and answers for all five Deep Learning implementations using Python, TensorFlow and Keras. Includes architecture diagrams, important code snippets, formulas, and a quick revision table.

## Table of Contents

- [Practical 1 — Feedforward Neural Network](#practical-1--feedforward-neural-network)
- [Practical 2 — Image Classification using CNN](#practical-2--image-classification-using-cnn)
- [Practical 3 — Anomaly Detection using Autoencoder](#practical-3--anomaly-detection-using-autoencoder)
- [Practical 4 — Continuous Bag of Words (CBOW)](#practical-4--continuous-bag-of-words-cbow)
- [Practical 5 — Transfer Learning using CNN](#practical-5--transfer-learning-using-cnn)
- [Common Deep Learning Viva Questions](#common-deep-learning-viva-questions)
- [Important Keras Functions](#important-keras-functions)
- [Categorical vs Sparse Categorical Crossentropy](#categorical-vs-sparse-categorical-crossentropy)
- [Activation Functions](#activation-functions)
- [Last-Minute Revision](#last-minute-revision)

## Practical 1 — Feedforward Neural Network

**Implementation:** [`practical_1.txt`](practical_1.txt)

**Aim:** Implement an FNN using Keras and TensorFlow to classify handwritten digits using the SGD optimizer.

```mermaid
flowchart TD
    A[Input: 28 × 28] --> B[Flatten: 784]
    B --> C[Dense: 128 + ReLU]
    C --> D[Dense: 64 + ReLU]
    D --> E[Dense: 10 + Softmax]
```

**1. What is Deep Learning?**

Deep Learning is a subset of machine learning that uses neural networks with multiple layers to automatically learn complex features from data.

**2. What is a Feedforward Neural Network (FNN)?**

A neural network in which information flows from the input layer through hidden layers to the output layer without feedback connections.

**3. Which dataset are we using?**

MNIST, which contains 60,000 training images and 10,000 testing images of handwritten digits from 0 to 9. Each image is 28 × 28 pixels.

**4. Why do we divide pixel values by 255?**

To normalize pixel values from [0, 255] to [0, 1], helping stabilize and improve training.

**5. What is the purpose of the Flatten layer?**

It converts multidimensional input into a one-dimensional vector. For MNIST, 28 × 28 = 784.

**6. What is a Dense layer?**

A fully connected layer in which every neuron receives input from every neuron in the previous layer.

**7. What is an activation function?**

A mathematical function that determines a neuron's output. Nonlinear activation functions allow neural networks to learn complex relationships.

**8. Why do we use ReLU?**

ReLU introduces nonlinearity, is computationally efficient, and helps reduce the vanishing gradient problem.

$$f(x)=\max(0,x)$$

**9. Why do we use Softmax in the output layer?**

It converts output scores into class probabilities whose sum is 1.

**10. Why are there 10 neurons in the output layer?**

MNIST contains 10 classes, representing digits 0–9.

**11. What is SGD?**

Stochastic Gradient Descent updates model weights using gradients calculated from individual samples or mini-batches.

$$w_{new}=w_{old}-\eta\frac{\partial L}{\partial w}$$

Here, $\eta$ is the learning rate.

**12. What is backpropagation?**

An algorithm that calculates gradients of the loss function with respect to network weights by propagating gradients backward through the network.

**13. What is the purpose of `validation_split=0.1`?**

It reserves 10% of the supplied training data for validation during training.

**14. What is the architecture of our FNN?**

Input (28 × 28) → Flatten (784) → Dense (128, ReLU) → Dense (64, ReLU) → Dense (10, Softmax).

---

## Practical 2 — Image Classification using CNN

**Implementation:** [`practical_2.txt`](practical_2.txt)

**Aim:** Build a CNN to classify CIFAR-10 images into ten categories.

```mermaid
flowchart TD
    A[Input: 32 × 32 × 3] --> B[Conv2D: 32 + ReLU]
    B --> C[MaxPooling2D]
    C --> D[Conv2D: 64 + ReLU]
    D --> E[MaxPooling2D]
    E --> F[Conv2D: 128 + ReLU]
    F --> G[MaxPooling2D]
    G --> H[Flatten]
    H --> I[Dense: 128 + ReLU]
    I --> J[Dropout: 0.3]
    J --> K[Dense: 10 + Softmax]
```

**15. What is CNN?**

A Convolutional Neural Network uses convolutional filters to automatically extract spatial features from input data, particularly images.

**16. Which dataset are we using?**

CIFAR-10, containing 50,000 training images and 10,000 testing images belonging to 10 classes. Each image is 32 × 32 × 3.

**17. Why are there three channels?**

Because the images are RGB: Red, Green and Blue.

**18. What is convolution?**

The operation of sliding a learnable filter over an input image to generate a feature map.

**19. What is a kernel or filter?**

A small matrix (or tensor for multi-channel inputs) of learnable weights used to extract features such as edges, textures and patterns.

**20. What is stride?**

The number of positions by which a filter moves across the input.

**21. What is padding?**

Adding extra values, usually zeros, around the input boundary.

- `same`: Preserves spatial dimensions when stride is 1.
- `valid`: No padding, which generally reduces dimensions.

**22. What is MaxPooling?**

A downsampling operation that selects the maximum value from a region of the feature map.

Example: 2 × 2 max pooling with stride 2:

```text
1  3 | 2  4         6  4
5  6 | 1  2   -->   7  9
-----+-----
7  2 | 8  1
3  4 | 2  9
```

**23. Why do we increase filters from 32 to 64 to 128?**

Earlier layers learn simple features such as edges, while deeper layers need greater capacity to learn complex features.

**24. What is Dropout?**

A regularization technique that randomly disables a fraction of activations during training to reduce overfitting.

**25. What does `Dropout(0.3)` mean?**

Approximately 30% of activations are randomly set to zero during training.

**26. Why do we use Adam instead of SGD?**

Adam adaptively adjusts parameter updates using estimates of first and second gradient moments, often providing faster convergence.

**27. What is `np.argmax()`?**

It returns the index of the maximum value. We use it to identify the class with the highest predicted probability.

**28. Why do we use `x_test[index:index+1]`?**

To preserve the batch dimension required by the model.

| Expression | Shape |
|---|---|
| `x_test[index]` | `(32, 32, 3)` |
| `x_test[index:index+1]` | `(1, 32, 32, 3)` |

**29. What is confidence in image classification?**

The highest predicted class probability expressed as a percentage. It is not necessarily a guarantee of correctness.

```python
confidence = np.max(prediction[0]) * 100
```

**30. What is the difference between FNN and CNN?**

| FNN (dense network in Practical 1) | CNN |
|---|---|
| Fully connected layers | Convolutional layers |
| Does not explicitly preserve spatial structure | Extracts spatial features |
| No convolutional weight sharing | Shares filter weights |
| General vector inputs | Particularly suitable for images |

A CNN can also be a feedforward network; this comparison refers to the dense FNN used in Practical 1.

---

## Practical 3 — Anomaly Detection using Autoencoder

**Implementation:** [`practical_3.txt`](practical_3.txt)

**Aim:** Detect anomalies in MNIST using reconstruction error. Digit 0 is normal; digits 1–9 are anomalous.

```mermaid
flowchart LR
    A[Input: 784] --> B[Encoder: 64]
    B --> C[Latent: 32]
    C --> D[Decoder: 64]
    D --> E[Output: 784]
```

**31. What is an autoencoder?**

A neural network that learns a representation of input data and attempts to reconstruct the original input.

**32. What are the main components of an autoencoder?**

Encoder, latent representation and decoder.

**33. What is an encoder?**

A network that compresses the input into a lower-dimensional representation in this implementation.

**34. What is a decoder?**

A network that reconstructs the original input using the latent representation.

**35. What is latent space?**

A learned representation containing compressed features of the original input.

**36. What is a bottleneck layer?**

The compressed intermediate layer that forces the autoencoder to learn important features. In our implementation, it contains 32 neurons.

**37. Why are we training only on digit 0?**

```python
normal_data = x_train[y_train == 0]
```

We consider digit 0 as normal data. Training only on normal patterns helps the model reconstruct normal inputs better than anomalous inputs.

**38. Why are input and output training data the same?**

```python
autoencoder.fit(normal_data, normal_data)
```

Because the objective is to reconstruct the original input rather than predict a separate class label.

**39. What is reconstruction error?**

The difference between the original input and reconstructed output, measured here using mean squared error.

$$MSE=\frac{1}{n}\sum_{i=1}^{n}(x_i-\hat{x}_i)^2$$

**40. How do we calculate the reconstruction error in our program?**

```python
test_error = np.mean((x_test - predictions)**2, axis=1)
```

We calculate the mean squared difference across all 784 pixels for each image.

**41. What is the purpose of `axis=1`?**

It calculates the mean across the features of each individual sample rather than across all samples.

**42. How do we calculate the anomaly threshold?**

```python
threshold = np.percentile(train_error, 95)
```

The threshold is the 95th percentile of normal training reconstruction errors. Approximately 95% of these errors fall below or at this threshold.

**43. How do we detect anomalies?**

```python
anomalies = test_error > threshold
```

If the reconstruction error exceeds the threshold, the image is considered anomalous. Otherwise it is considered normal.

**44. Why do we use Sigmoid in the decoder output?**

Sigmoid produces values between 0 and 1, matching the normalized input pixel range.

**45. Why does the reconstructed digit 7 look like digit 0?**

Because the model was trained only on digit 0 and has primarily learned features associated with normal images. Anomalous inputs may therefore be reconstructed poorly.

**46. What is the difference between MSE and MAE?**

| MSE | MAE |
|---|---|
| Mean Squared Error | Mean Absolute Error |
| Squares errors | Uses absolute differences |
| Penalizes large errors more strongly | Less sensitive to large errors |

**47. Is an autoencoder supervised or unsupervised?**

Generally, autoencoder training is considered unsupervised or self-supervised. Our implementation uses labels to select normal training samples, but reconstruction training itself does not require class labels.

**48. What are the applications of autoencoders?**

Fraud detection, network intrusion detection, dimensionality reduction, image denoising and industrial defect detection.

---

## Practical 4 — Continuous Bag of Words (CBOW)

**Implementation:** [`practical_4.txt`](practical_4.txt)

**Aim:** Predict a target word from surrounding context words using CBOW.

```mermaid
flowchart TD
    A[4 context word IDs] --> B[Embedding: 4 × 10]
    B --> C[GlobalAveragePooling1D: 10]
    C --> D[Dense: 6 + Softmax]
    D --> E[Predicted target word]
```

**49. What is CBOW?**

Continuous Bag of Words is a Word2Vec architecture that predicts a target word from its surrounding context words.

**50. What is Word2Vec?**

A neural network-based technique for learning dense vector representations of words.

**51. What is word embedding?**

A numerical vector representing a word in a continuous vector space.

**52. What is vocabulary?**

The collection of unique words present in the training corpus.

```python
vocab = sorted(set(words))
```

**53. Why do we use `set()`?**

To remove duplicate words and create a unique vocabulary.

**54. Why do we use `enumerate()`?**

To assign a unique numerical index to each vocabulary word.

```python
word_to_idx = {w: i for i, w in enumerate(vocab)}
```

**55. What is window size?**

The number of context words considered on each side of the target word.

Our window size is 2, so the model receives four context words.

```text
 i   love   [deep]   learning   and
 └──────┘      ↑     └────────────┘
 Left context  Target  Right context
```

**56. Explain the training data generation.**

```python
X.append(data[i-window:i] + data[i+1:i+window+1])
y.append(data[i])
```

The first slice selects the left context, the second slice selects the right context, and `data[i]` selects the target word.

**57. How many vocabulary words and training samples do we have?**

```text
i love deep learning and i love machine learning
```

There are 9 total words, 6 unique words and 5 training samples with a window size of 2.

**58. What does `Embedding(len(vocab), 10)` mean?**

It creates a trainable embedding vector containing 10 numerical values for every unique vocabulary word.

**59. Why do we use `GlobalAveragePooling1D()`?**

It averages the embeddings of all context words to produce a single feature vector.

**60. Why is it called Bag of Words?**

Because the averaging operation does not preserve the order of the context words.

**61. Why do we train for 300 epochs?**

Our dataset is extremely small. More epochs allow the model to repeatedly learn the available context-target relationships. This is a demonstration, not evidence of generalization to unseen sentences.

**62. What is the difference between CBOW and Skip-gram?**

| CBOW | Skip-gram |
|---|---|
| Context words → Target word | Target word → Context words |
| Predicts the missing center word | Predicts surrounding words |

**63. Can our CBOW model predict words outside the vocabulary?**

No. Words outside the training vocabulary are called out-of-vocabulary (OOV) words, and our implementation cannot process them.

**64. Is CBOW a next-word prediction model?**

No. It predicts a target word from surrounding words, including words appearing before and after it.

---

## Practical 5 — Transfer Learning using CNN

**Implementation:** [`practical_5.txt`](practical_5.txt)

**Aim:** Reuse a pretrained MobileNetV2 model, train a custom classifier, and fine-tune selected pretrained layers on CIFAR-10.

```mermaid
flowchart TD
    A[Input: 32 × 32 × 3] --> B[Resize: 96 × 96 × 3]
    B --> C[Rescale to -1 to 1]
    C --> D[Pretrained MobileNetV2]
    D --> E[GlobalAveragePooling2D]
    E --> F[Dense: 128 + ReLU]
    F --> G[Dropout: 0.2]
    G --> H[Dense: 10 + Softmax]
```

**65. What is transfer learning?**

Reusing knowledge learned by a pretrained model on one task to solve another related task.

**66. Which pretrained model are we using?**

MobileNetV2, pretrained on the ImageNet dataset.

**67. What is ImageNet?**

A large-scale image dataset. The commonly used ImageNet classification benchmark contains approximately 1.2 million training images across 1,000 classes.

**68. Why are we using MobileNetV2 instead of VGG16?**

MobileNetV2 uses depthwise separable convolutions and has fewer parameters, making it suitable for resource-constrained systems.

**69. What is depthwise separable convolution?**

It divides standard convolution into two operations:

- Depthwise convolution: Applies a separate spatial filter to each input channel.
- Pointwise convolution: Uses 1 × 1 convolution to combine channels.

This reduces computational complexity.

**70. What is `weights='imagenet'`?**

It loads weights learned during training on ImageNet instead of randomly initializing the network.

**71. What is `include_top=False`?**

It removes the original ImageNet classification head so that we can add our own classifier.

**72. What is freezing?**

```python
base_model.trainable = False
```

Freezing prevents pretrained weights from being updated during training.

**73. Why do we freeze pretrained layers?**

To preserve previously learned features, reduce the number of trainable parameters and train the new classifier efficiently.

**74. What is fine-tuning?**

Unfreezing selected pretrained layers and updating their weights to adapt the model to a new task.

**75. Why do we unfreeze the last 20 layers?**

Higher layers generally contain more task-specific features. Updating them helps adapt the pretrained model to CIFAR-10. BatchNormalization layers remain frozen in our implementation.

**76. Why do we resize images to 96 × 96?**

To match the selected MobileNetV2 input configuration and use pretrained weights provided for that resolution.

**77. Why do we rescale images between -1 and 1?**

```python
Rescaling(1./127.5, offset=-1)
```

Because MobileNetV2's pretrained ImageNet model expects input in this range. The input to this preprocessing layer is the original pixel range [0, 255].

**78. What is GlobalAveragePooling2D?**

It calculates the average of every feature map across its spatial dimensions, producing one value per channel.

**79. What is the difference between Flatten and GlobalAveragePooling2D?**

| Flatten | GlobalAveragePooling2D |
|---|---|
| Converts all values into a vector | Averages each feature map |
| Preserves every activation | Summarizes spatial activations |
| Can increase classifier parameters | Typically reduces classifier parameters |

**80. Why do we keep BatchNormalization frozen?**

To preserve learned normalization statistics and prevent unstable updates during fine-tuning, especially with a small dataset.

**81. Why do we reduce the learning rate during fine-tuning?**

```python
Adam(learning_rate=0.00001)
```

A smaller learning rate allows gradual weight updates without significantly disturbing useful pretrained features.

**82. Why do we compile the model again after unfreezing?**

Because the trainable parameters have changed. Recompiling allows Keras to use the updated trainable configuration and optimizer.

**83. What is the difference between feature extraction and fine-tuning?**

| Feature extraction | Fine-tuning |
|---|---|
| Pretrained layers frozen | Selected pretrained layers unfrozen |
| Only new classifier trained | Classifier and selected base layers trained |
| Lower training computational cost | Higher training computational cost |

**84. What is the difference between classification, object detection and segmentation?**

| Task | Output | Example |
|---|---|---|
| Classification | Image-level class label | Dog |
| Object detection | Class labels and bounding boxes | Dog at a specified location |
| Segmentation | Pixel-level labels or masks | Pixels belonging to the dog |

**85. Does our Practical 5 actually perform object detection?**

No. Strictly speaking, it performs image classification using transfer learning. Object detection also requires localization, such as bounding box prediction. Sir's VGG16 reference implementation follows the same classification approach.

---

## Common Deep Learning Viva Questions

These questions can be asked for any of the five practicals.

| Question | Answer |
|---|---|
| What is TensorFlow? | An open-source framework for machine learning and deep learning. |
| What is Keras? | A high-level deep learning API used to build and train neural networks. |
| What is a tensor? | A multidimensional numerical array. |
| What is an epoch? | One complete pass through the training dataset. |
| What is batch size? | Number of samples processed in one training step. |
| What is an iteration? | One training step, typically involving one weight update. |
| What is learning rate? | Controls the magnitude of weight updates. |
| What is a loss function? | Measures the discrepancy between predictions and expected outputs. |
| What is an optimizer? | An algorithm that updates weights to minimize loss. |
| What is a hyperparameter? | A configuration chosen before or during training, such as learning rate or batch size. |
| What are model parameters? | Learnable weights and biases. |
| What is overfitting? | Learning training-specific patterns that do not generalize well to unseen data. |
| What is underfitting? | Failing to learn sufficient patterns even from training data. |
| What is regularization? | Techniques used to reduce overfitting. |
| What is forward propagation? | Passing input through the network to generate output. |
| What is a gradient? | The derivative indicating how a change in a parameter affects loss. |
| What is vanishing gradient? | Gradients become extremely small in earlier layers, slowing learning. |
| What is exploding gradient? | Gradients become excessively large, causing unstable training. |

## Important Keras Functions

| Function | Purpose |
|---|---|
| `Sequential()` | Creates a linear stack of layers |
| `compile()` | Configures optimizer, loss and metrics |
| `fit()` | Trains the model |
| `evaluate()` | Calculates loss and metrics |
| `predict()` | Generates predictions |
| `summary()` | Displays architecture and parameter counts |
| `history.history` | Stores metrics recorded during training |

## Categorical vs Sparse Categorical Crossentropy

Sir's Practical 5 uses categorical crossentropy, while our implementation uses sparse categorical crossentropy.

| Categorical Crossentropy | Sparse Categorical Crossentropy |
|---|---|
| One-hot encoded labels | Integer encoded labels |
| `[0, 0, 1, 0]` | `2` |
| Multiclass classification | Multiclass classification |
| Same underlying loss calculation | Same underlying loss calculation |

For a true class index $c$ with predicted probability $p_c$, the crossentropy loss is $-\log(p_c)$.

## Activation Functions

| Function | Formula | Range / purpose |
|---|---|---|
| ReLU | $\max(0,x)$ | Nonnegative; hidden layers |
| Sigmoid | $1/(1+e^{-x})$ | (0, 1); normalized autoencoder output |
| Tanh | $\tanh(x)$ | (-1, 1); nonlinear hidden activation |
| Linear | $f(x)=x$ | Unbounded; regression outputs |
| Softmax | $e^{z_i}/\sum_j e^{z_j}$ | Class probabilities summing to 1 |

## Last-Minute Revision

| Parameter | P1: FNN | P2: CNN | P3: Autoencoder | P4: CBOW | P5: Transfer |
|---|---|---|---|---|---|
| Dataset | MNIST | CIFAR-10 | MNIST | Text | CIFAR-10 |
| Optimizer | SGD | Adam | Adam | Adam | Adam |
| Loss | SCCE | SCCE | MSE | SCCE | SCCE |
| Output activation | Softmax | Softmax | Sigmoid | Softmax | Softmax |
| Main layer | Dense | Conv2D | Encoder/Decoder | Embedding | MobileNetV2 |
| Epochs | 5 | 15 | 10 | 300 | 3 + 2 |
| Output neurons | 10 | 10 | 784 | 6 | 10 |
| Evaluation | Accuracy | Accuracy | Reconstruction error | Word prediction | Accuracy |

**SCCE:** Sparse Categorical Crossentropy. **MSE:** Mean Squared Error.

### Revision checklist

- [ ] Explain why each layer is used.
- [ ] Remember dataset sizes and input/output shapes.
- [ ] Explain why each optimizer, loss function and activation is selected.
- [ ] Understand `fit()`, `evaluate()`, `predict()` and `np.argmax()`.
- [ ] Explain reconstruction error and the 95th-percentile threshold.
- [ ] Explain CBOW context, target, vocabulary and embeddings.
- [ ] Explain freezing, fine-tuning and recompilation in transfer learning.
- [ ] Distinguish classification from object detection.

> Focus on understanding the implementation and explaining its output, rather than memorizing the code alone.
