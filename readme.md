# Machine Learning From Scratch & Deep Learning Fundamentals

This repository contains multiple machine learning and deep learning projects implemented with a strong emphasis on **conceptual understanding** rather than heavy reliance on high-level libraries.  
The goal of these projects is to understand **how models actually learn internally**, starting from mathematical foundations and gradually moving toward modern deep learning architectures.

---

## 📌 Projects Included

### 1️⃣ Placement Prediction using Logistic Regression (From Scratch)

A placement prediction system built **entirely from scratch** using **Python, NumPy, and Pandas**, without using libraries such as scikit-learn.

#### Problem Statement
Predict whether a student will be placed or not based on features such as:
- CGPA  
- Number of internships  
- Number of projects  
- Aptitude test score  

#### Approach
- Manual feature selection and preprocessing
- Feature standardization using mean and standard deviation
- Logistic Regression implemented using:
  - Sigmoid activation
  - Binary cross-entropy loss
  - Gradient descent
- Manual accuracy computation
- User-input based prediction with probability output

#### Key Learnings
- How Logistic Regression works mathematically
- Why feature scaling is important
- How gradient descent updates weights
- Difference between memorization and learning
- What ML libraries abstract internally

---

### 2️⃣ MNIST Digit Classification (Neural Network From Scratch – NumPy Only)

A handwritten digit classifier for the MNIST dataset implemented **entirely using NumPy and mathematics**, without using PyTorch, TensorFlow, or scikit-learn.

#### Problem Statement
Given a 28×28 grayscale image of a handwritten digit (0–9), predict the correct digit.

#### Model Architecture
28×28 Image → Flatten (784)
→ Hidden Layer (128 neurons, ReLU)
→ Output Layer (10 neurons, Softmax)

markdown
Copy code

#### Approach
- MNIST loaded from a preprocessed pickle file (`mnist.pkl`)
- One-hot encoding of labels
- He weight initialization
- Implementation of:
  - ReLU activation
  - Softmax activation
  - Cross-entropy loss
- Mini-batch gradient descent
- Data shuffling every epoch for stable learning

#### Results
- Achieves approximately **70–80% accuracy**
- Lower accuracy compared to CNNs due to loss of spatial information
- Focus is on **learning mechanics**, not performance optimization

#### Key Learnings
- How neural networks learn using backpropagation
- Importance of initialization and learning rate
- Why CNNs outperform fully connected networks on images
- How deep learning frameworks abstract low-level math

---

## 🛠 Technologies Used
- Python
- NumPy
- Pandas
- Linear algebra & calculus
- MNIST dataset (pickle format)

---

## 📂 Repository Structure

.
├── placement_from_scratch.py
├── placement_data.csv
├── mnist_numpy_fixed.py
├── README.md

yaml
Copy code

*(Dataset files are excluded from version control where appropriate.)*

---

## 📚 Overall Learning Outcome

Through these projects, I developed a strong foundation in:
- Classical machine learning algorithms
- Neural networks and backpropagation
- Optimization using gradient descent
- Data preprocessing and scaling
- Understanding models beyond library usage

These implementations prioritize **clarity, correctness, and learning depth** over convenience.

---

### Author
**Pranav P**