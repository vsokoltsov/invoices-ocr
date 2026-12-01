# LayoutLMv3

* Official paper [LayoutLM: Pre-training of Text and Layout for Document Image Understanding](https://arxiv.org/pdf/1912.13318)
* [🤗HuggingFace](https://huggingface.co/docs/transformers/model_doc/layoutlmv3)

## Architecture

![An example of LayoutLM, where 2-D layout and image embeddings are integrated into the original BERT architecture.
The LayoutLM embeddings and image embeddings from Faster R-CNN work together for downstream tasks.](../assets/layoutlm_architecture.png)

An example of LayoutLM, where 2-D layout and image embeddings are integrated into the original BERT architecture.
The LayoutLM embeddings and image embeddings from Faster R-CNN work together for downstream tasks.

## Description

* On the contrast with BERT, LayoutLM use as inputs:
    1. Text embeddings
    2. position embeddings
    3. 2D position embedding - denotes position of token withing a document
    4. Image embedding - for scanned token images within a document

* Why add these inputs?
  * 2D position can capture the relationship among tokens withing document
  * image embedding captures appeareance features: font directions, types, colors, ...
* Also adpots multi-task learning objective, including Masked Visual-Language Model (MVLM) loss and Multi-label Document Classification (MDC) loss
* Focus is the document pre-training based on scanned document images
  * Reason: digital-born documents are less challenging since they might be considered as a special case where OCR is not required
  * Pretrained dataset IIT-CDIP Test Collection 1.0
    * 6+ million scanned documents
    * 11 million scanned document images
    * Categories including:
      * letter
      * memo
      * email
      * file-folder
      * form
      * handwritten
      * invoice
      * advertisement
      * budget
      * news
      * articles
      * presentation
      * scientific publication
      * questionnaire
      * resume
      * scientific report
      * specification
      * ...
  * Benchmark datasets:
    * FUNSD dataset - spatial layout analysis and form understanding
    * SROIE dataset - scanned receipts information extraction
    * RVL-CDIP - document image classification
      * 400000 grayscale images in 15 classes
  * Based on experiments' results, pre-trained LayoutLM model significantly outperforms several SOTA pre-trained models on the benchmark datasets mentioned above

### BERT comparison

* BERT is an attention-based bidirectional language modeling approach
* Shows effective knowledge transfer from self-supervised task with large-scale training data
* Two steps:
  * Pre-training
    * Objectives used for learning language representation:
      * MLM (Masked Language Modeling)
      * NSP (Next Sentence Prediction)
    * Objective: recover these masked tokens
    * NSP is binary classification task taking part of sentences as inputs
      * It classifies whether they are two consecutive sentences
  * Fine-tuning
    * task-specific datasets are used to update all parameters in an end-to-end way

#### Archutecture of BERT

In short, it is multi-layer bidirectional Transformer encoder:
  1. Accepts a sequence of tokens
  2. Stacks multiple layers to produce final representation

In detail:
  1. Given set of tokens prcessed using [WordPiece](https://huggingface.co/learn/llm-course/chapter6/6)
  2. Input embeddings are computed by summing the corresponding word, position and segment embeddings
  3. Input embeddings are passed through a multi-layer bidirectional Transfer
  4. It can generate contextualized representations with an adaptive attention mechanism

### LayoutLM

* Limitations of BERT
  * It leverages text information only for any kind of inputs
  * For visually rich documents, there is much more information that can be encoded into the pre-trained model
* LayoutLM proposes ti unitilize the visually rich information from document layouts and align them with text inputs
* Features that substantially improve the language representation in a visually rich document:
  * **Document Layout Information**
    * Relative positions of words in a document contribute a lot to the semantic representation
      * Example: form values (Value for "Passport ID" field most likely will be located on the right of the label for LTR - left to right - languages)
    * One can embed these relative positions information as 2D position representation
    * With help of self-attention mechanism in Transformer, embedding of 2D position features into language representation will better alighn the layout information
  
  * **Visual information**
    * Documents contain some visual signals to show the importance and priority of document segments
      * Represented by image features
      * Effecitvely utilized in document representations
    * Whole image can indicate the document layout
      * Essential for document image classification
    * Word-level visual features and styles (bold, underline, italic, etc) provide hints for the sequence labling tasks


#### Architecture

* Use BERT architecture as the backbone
* Add new input embeddings
* Implement in for taking advantage of existing pre-trained models and adapt to document image understanding task

New input embeddings are:

##### 2D position embedding

* Aims to model the relative spatial position in a document
* For representing the spatial position of elements in scanned image, consider document page as a coordinate system with top-left origin
* The `bounding box` can be precisely defined by $\large (x_0, y_0, x_1, y_1)$, where
  * $\large (x_0, y_0)$ is upper left in the bbox
  * $\large (x_1, y_1)$ is lower right
* Add four position embedding layers with two embedding tables
* Embedding layers representing the same dimension share the same embedding table
  * Look at position embedding of $\large x_0$ and $\large x_1$ in table $\large X$
  * Lookup $\large y_0$ and $\large y_1$ in table $\large Y$

##### Image embedding

* Represent image features in language representation
* With bbox of each word from OCR results, image is splitted into several pieces
* Each piece have a one-to-one correspondence with the words
* Generate image region features with these pieces of images from the Faster R-CNN as token image embeddings
* For the `[CLS]` token, Faster R-CNN model is also used to produce embeddings using the whole scanned document image as the Region of Interest (ROI)
  * It benefits the downstream tasks which need the representation of the `[CLS]` token

#### Pre-training

##### Task #1: Masked Visual-Language Model

* Propose the Masked Visual-language Model (MVLM) to learn the language representation with the clues of 2D position and text embeddings
* Randomly mask some of the input tokens, but keep the corresponding 2D position embeddings
* Then the modelk is trained to predict the masked tokens given the contexts
* Model only only understands the language contexts, but also utilizes corresponding 2-D position information => bridge the gap between the visual and language modalities

##### Task #2: Multi-label Document Classification

* For document image understnading, many tasks require the model to generate high-quality document-level representation
* Given a set of scanned documents, use document tags to supervise the pre-training process
  * Model can cluster the knowledge from different domains
  * Generate better document-level representation
* It is optional during pre-training and might not be used for pre-training larger models in the future
  * MDC (Multi-label Document Classification) loss needs the lable for each document image that might not exist for large datasets

#### Fine-tuning

* Fine-tuned on tasks:
  * Form understanindg task
    * Predicts $\{B, I, E, S, O\}$ tags for each token and uses sequential labeling to detect type of entity in the dataset
  * Receipt-undetstaning task
    * Predicts $\{B, I, E, S, O\}$ tags for each token and uses sequential labeling to detect type of entity in the dataset
  * Document image classification
    * Predicts the class labels using the representation of the `[CLS]` token

#### Document pre-processing

* In order to unitilize the layout information, needs to obtain the location of each token
* Pre-training dataset contains only pure texts without corresponding bounding boxes
* With usage of [Tesseract](https://tesseract-ocr.github.io/), it was possible to obtain both recognition and 2-D positions

#### Model Pre-training

* Initialize weight with pre-trained BERT base model
  * For all modules except 2D position embeddings layer
* Base BERT model has the same architecture
* Select 15% of the input tokens for prediction
* Replace masked tokens with 
  * **80%** `[MASK]` token 80% of the time
  * **10%** random token
  * **10%** unchanged token
* Model predicts the corresponding token with the cross-entropy loss
* In addition, add 2D position embedding layers with embedding representations $\large (x_0, y_0, x_1, y_1)$, where
  * $\large (x_0, y_0)$ is upper left in the bbox
  * $\large (x_1, y_1)$ is lower right
* Since document layout may vary in different page size, they were scaled to _"virtual"_ coordinate
  * Actual coordinate is scaled to have a value from 0 to 1000
* Use ResNet-101 as the backbone network in the Faster R-CNN model, which is pre-trained on the Visual Genome dataset

#### Task-specific Fine-tuning

* Model was evaluated on these document image undestanding tasks: **Form Understanding**, **Receipt Understanding** and **Document Image Classification**
* Followed typical fune-tuning strategy and update all parameters in an end-to-end way on task-specific dataset

##### Form understanding

* **Objective**: extract and structure the textual content of forms
* Aims to extract key-value pairs from the scanned form images, in particular:
  * **Semantic labeling**
    * Aggregating words as semantic entitites
    * Assigning pre-defined labels to them
  * **Semantic linking**
    * Predicting the relations between semantic entities
* Main focus on the **semantic labeling** task
* For fine-tuning, the **semantic labeling** was treated as a **sequence labeling problem**
* Pass the final representation into a linear layer followed by a softmax layer to predict the label of each token

##### Receipt Understanding

* **Objective**: Fill several pre-defined semantic slots according to the scanned receipt images
  * Given set of receipts, fill specific slots (i.g., company, address, date and total)
* Requires labeling all matched entities and key-value pairs
* Number of semantic slots is fixed with pre-defined keys
* Needs to predict the corresponding values using the sequence labeling method

##### Document Image Classification

* **Objective**: with visually rich document, predict the corresponding category for each document image
* Model includes not only image representation, but also text and layout information

#### Results

##### Form understanding

* LayoutLM model substantially outperforms existing SOTA pre-training baselines (BERT and RoBERTa)
* It achieves the best performance of `0.7927`
  * Using the text layout and image information at the same time
  
![Model accuracy (Precision, Recall, F1) on the FUNSD dataset](../assets/layoutlm_results_table_1.png)

> Model accuracy (Precision, Recall, F1) on the FUNSD dataset

* For different data settings, the overall accuracy is monotonically increased as more epochs are trained during the pre-trained step
* Accuracy is also improved as more data is fed into the LayoutLM model
* Since the FUNSD dataset contains only 149 images for fine-tuning, the results confirm that _the pre-training of text and layout is effective for scanned document understanding especially with low resource settings_

![LayoutLMBASE (Text + Layout, MVLM) accuracy with different data and epochs on the FUNSD dataset](../assets/layoutlm_results_table_2.png)

> $LayoutLM_{BASE}$ (Text + Layout, MVLM) accuracy with different data and epochs on the FUNSD dataset

* $LayoutLM_{BASE}$ model initialized with $RoBERTa_{BASE}$ outperforms $BERT_{BASE}$ by `2.1` points in `F1`
* For the LARGE setting, $LayoutLM_{LARGE}$ model initialized with $RoBERTa_{LARGE}$ further improve `1.3` points over $BERT_{LARGE}$

![Different initialization methods for BASE and LARGE (Text + Layout, MVLM)](../assets/layoutlm_results_table_3.png)

> Different initialization methods for BASE and LARGE (Text + Layout, MVLM)

##### Receipt Understanding

* As it was testing only the performance of the Key Information Extraction taskl in SROIE, it would require to eliminate the effect of incorrect OCR results
* For that, the training data was pre-processed by using ground truth OCR and run set of experiments with baseline models, together with LayoutLM model
* $LayoutLM_{LARGE}$ achieves an `F1` score of `0.9524`, which is significantly better than the first place in the leaderboard

![Model accuracy (Precision, Recall, F1) on the SROIE dataset](../assets/layoutlm_results_table_4.png)

> Model accuracy (Precision, Recall, F1) on the SROIE dataset

##### Document Image Classification

* Both BERT and RoBERTa underperforms in the image-based approach
  * It illustrates the the text information is not sufficient for this task
* Even without image features, LayoutLM still outperforms the single model - accuracy is `94.42%`

![ Classification accuracy on the RVL-CDIP dataset](../assets/layoutlm_results_table_5.png)

>  Classification accuracy on the RVL-CDIP dataset

### Other approaches


#### Rule-based

* Contains two types of analysis methods
  * **bottom-up**
    * Usually detect the connected components of black pixels as the basic computational units
    * document segmentation process is
      * combine them into higher-level structures through different heuristics
      * label them according to different structural features
    * Example: Docstrum algorithm
      * It groups connected components on a polar structures to derive the final segmentation
      * Uses a special distance-metric between different components to construct a physical page structure
      * Time complexity is further reduced by using heuristics and path compression algorithms
  * **top-down**
    * Often recursively split a page into columns, blocks, text lines and tokens
    * X-Y cut:
      * Proposes replacing the basic unit with the black pixels from all the pixels
      * Decompose the document with it in order to establish an X-Y tree
* These methods require extensive human effort to figureout better rules
  * They sometimes failing to generalize to documents from other sources

#### Machine learning

* Considers the layout information of a document as a parsing problem
* globally search the optimal parsing tree based on a grammar-based loss function
* Utilize a machine learning approach to select features and train all parameters
* Most efforts have been devoted to the recognition of isolated handwritten and printed characters
* SVM and GMM models have been used in document layout analysis tasks
  * Usually time-consuming to design manually crafted features
  * Difficult to obtain a highly abstract semantic context

#### Deep Learning

* Stacking multi-layer neural networks prooved to be effective in many research areas
* CNN treat the document semantic structure extraction task as a pixel-by-pixel classification problem
* Propose multimodal neural network, that considers visual and textual information
  * Limitation: used neural network to assist heuristic algorithms to classify candidate bounding boxes, not end-to-end approach
* Overall limitations:
  * Model often rely on limited labeled data, while leaving a large amount of unlabeled data unused
  * Current DL models leverage pre-trained CV or NLP models, but do not consider the joint pre-training of text and laout

## Implementation

## Experiments

### 24.11.2026

<TODO>