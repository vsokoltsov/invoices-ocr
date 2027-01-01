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

### Preprocessing

Preprocessing turns existing OCR words and reference annotation boxes into labeled page records. Steps 1–2 are shared DocILE preparation. Steps 3–7 are the LayoutLM label-building pipeline. Training can reuse saved page records. When it builds pages from prepared document rows, it starts at step 3.

The diagrams use a one-page invoice with two blocks. The left block contains the seller name `ACME LTD`. The right block contains the heading `Invoice` and the invoice number `42`.

#### 1. Flatten OCR and put words in row order

`ExtractOCRWords` reads the existing OCR hierarchy (pages, blocks, lines, and words) and makes one flat word list per document. It skips blank words and, by default, uses adjusted OCR boxes when they are available. The shared preparation also maps DocILE annotations to invoice field names. Then `OrderOCRWords` sorts the words by page, from top to bottom by row and left to right within each row. It joins them with spaces and records each word’s start and end character positions.

![Nested OCR words become a flat list. Row ordering produces ACME Invoice LTD 42 and assigns character positions to each word.](../assets/layoutlm-preprocess-01-ocr-reading-order.svg)

#### 2. Apply XY-cut to set the block reading order

The `preprocess layoutlm` command runs XY-cut by default. It tries to split each page at a wide empty gap between word boxes. It looks for a gap between left and right blocks first, then for a gap between top and bottom blocks. It repeats inside each block. When no suitable gap remains, it reads the block by row. In this example it reads `ACME LTD` together before moving to the right block. It rebuilds the text and offsets in the new order. Use `--no-xy-cut` to keep the row order from step 1. [XY-cut details](../xy_cut.md)

![The same word boxes appear in row order before XY-cut and in block order after it. The order changes from ACME Invoice LTD 42 to ACME LTD Invoice 42.](../assets/layoutlm-preprocess-02-xy-cut.svg)

#### 3. Decode the document columns

`DecodeDocuments` copies the DataFrame and reads `json_data` and `text_with_boxes`. It parses any JSON strings in those columns and converts nested NumPy arrays and values to Python lists and values. The OCR words and annotation coordinates keep their original values.

![A JSON string becomes a Python dictionary, and stored OCR arrays become Python lists.](../assets/layoutlm-preprocess-03-decode-documents.svg)

#### 4. Collect the reference annotation boxes

`CollectAnnotations` looks up the configured fields, such as `invoice.seller_name`. For each occurrence it pairs a page number with its box, checks both, and adds an entry with the field name, zero-based page number, and box. A field listed on several pages gives one entry per page-and-box pair. The entry’s position in the list becomes its annotation ID.

![Seller name and invoice number become two annotations on page 0, with IDs 0 and 1 and boxes on the 0–1 scale.](../assets/layoutlm-preprocess-04-collect-annotations.svg)

#### 5. Assign each OCR word to an annotation

`AssignWords` visits words in character-offset order. For each word it checks boxes on the same page. Coverage is the area shared by the two boxes divided by the **word box area**. A box qualifies if it covers at least the configured fraction of the word, which defaults to 50%. Among qualifying boxes, the highest coverage rounded to one decimal place wins. If that is tied, the smaller annotation box wins. If both are tied, the lower annotation ID wins.

The output groups words by page, records the winning annotation ID or `None` for each word, and keeps the set of annotation IDs that received a word. It also scales the OCR boxes from 0–1 to integer coordinates on the 0–1000 page scale.

![ACME and LTD go to the seller name, 42 goes to the invoice number, and Invoice has no owner. The step also scales each OCR box and records the matched annotation IDs.](../assets/layoutlm-preprocess-05-assign-words.svg)

#### 6. Check that the annotations received words

`ValidateMatches` rejects a document if it has no OCR words or if any selected annotation received no word. It uses a specific reason, `superseded_by_nested_annotation`, when an unmatched box covers **more than 80% of a matched annotation box** on the same page. In the diagram, the added address box covers the name box, but the smaller name box wins both words. The unmatched address box still causes the document to be rejected.

![The example passes because both annotation IDs have words. A variant fails when an added address box surrounds the winning name box and receives no words itself.](../assets/layoutlm-preprocess-06-validate-matches.svg)

#### 7. Create the page records

`CreatePages` makes one record for each page with OCR words. A word with no owner gets `O`. A word that starts a span gets a `B-` label. A word immediately after another word with the same annotation ID gets an `I-` label. A new page starts the sequence again. The code stores these labels as numeric IDs.

Each record contains `document_id`, `pdf_path`, `page`, `words`, `boxes`, and `labels`. The last three lists line up by index. These are the records passed to `InvoiceDataset`.

![The four words become one page record with four aligned boxes and label IDs 7, 8, 0, and 9.](../assets/layoutlm-preprocess-07-create-pages.svg)


### Dataset

#### Parameters

- `pages` contains prepared OCR words, their bounding boxes and target labels, and the document ID, page number, and PDF path.
- `tokenizer` converts each OCR word into one or more numeric token IDs.
- `converter` loads a cached page image or renders the page from the PDF. `image_processor` turns that image into the tensor the model reads.
- `ignore_index` defaults to `-100`. The loss and metrics skip positions with this target.
- `max_length` defaults to `512`. It counts text token pieces, special tokens, and padding.

#### Process

The dataset prepares each page once. Steps 1–3 prepare the whole page. Steps 4–8 repeat for each text window on that page. Step 9 shows when the dataset advances to the next page. Each window is one sample and uses the full image of its source page.

The diagrams follow one example invoice with four OCR words: `Invoice`, `ACME`, `LTD`, and `42`. The example uses illustrative token IDs and sets `max_length = 6` so the split and padding are easy to see. Boxes are in `[left, top, right, bottom]` order on a 0–1000 page scale. Label IDs `0`, `7`, `8`, and `9` stand for `O`, `B-SELLER_NAME`, `I-SELLER_NAME`, and `B-INVOICE_NUMBER`.

1. **Tokenize the whole page.** Check that every OCR word has a box and a label. Read the token IDs and the source word index of every piece. For example, both pieces of `Invoice` point to word `0`.

   ![Prepared invoice words, boxes, and labels go into the tokenizer. It returns six token pieces with source word indexes 0, 0, 1, 2, 2, and 3.](../assets/layoutlm-process-01-tokenize.svg)

2. **Load and process the page image.** Use the document ID, page number, and resolution to look up a cached PNG. If it is missing, render that page from the PDF and cache it. The image processor returns a tensor for the full RGB page.

   ![Page metadata leads to a cached or rendered RGB image. The image processor returns a full-page tensor with an example shape of 3 by 224 by 224.](../assets/layoutlm-process-02-page-image.svg)

3. **Group the pieces by OCR word.** Pair each token ID with its word index. This turns the flat token list into four lists, one per OCR word. A word with two pieces moves as a unit when the text is split into windows.

   ![The six token IDs are regrouped into lists for Invoice, ACME, LTD, and 42 using their source word indexes.](../assets/layoutlm-process-03-group-pieces.svg)

4. **Choose the words for the next window.** Reserve two of the six positions for special tokens. `Invoice` and `ACME` use three of the four text positions. The two pieces of `LTD` would overflow the budget, so `LTD` starts the next window.

   ![Invoice and ACME fit in the four-piece budget. LTD would bring the total to five, so the first window uses word indexes 0 and 1 and stops at index 2.](../assets/layoutlm-process-04-choose-window.svg)

5. **Add the start token.** Read its ID from the tokenizer. Give it a zero box, the ignored target `-100`, and word index `-1` because it has no source OCR word.

   ![The start token creates the first entry in four lists with ID 0, a zero box, label minus 100, and word index minus 1.](../assets/layoutlm-process-05-start-token.svg)

6. **Add text, boxes, and target labels.** Copy each word’s box to every piece. Give the first piece the target and source word index. The model still reads the later pieces, which have no target of their own. If a window starts inside a field, change its first word’s target from `I-` to `B-` for that window. Here, that happens to `LTD` in the second window.

   ![Both Invoice pieces share box A. Only the first piece receives the O target and source index 0. LTD starts the second window and receives B-SELLER_NAME in that sample.](../assets/layoutlm-process-06-align-labels.svg)

7. **Add the end token and count the padding.** The start token, three OCR pieces, and end token take five positions. All five have attention value `1`. The sample needs one padding position to reach six.

   ![The first window grows from four to five positions after the end token. Adding one pad next gives five attention values of 1 followed by 0.](../assets/layoutlm-process-07-end-and-padding.svg)

8. **Assemble and store the sample.** Pad the text arrays, convert them to integer tensors, and attach the floating-point page image tensor. The sample also carries the training targets and the indexes used to trace predictions back to the page.

   ![The stored sample lists all seven keys, example values, and shapes, including six token IDs, six boxes, and the full page image.](../assets/layoutlm-process-08-assemble-sample.svg)

9. **Finish the page and continue.** Start another window at the first unread word. Once all the words on the page are used, move to the next page. If the example has only one page, `len(dataset)` is `2`, and `dataset[1]` returns the saved window for `LTD` and `42`.

   ![Page 0 yields two samples. The complete dataset[1] dictionary shows token IDs, attention mask, boxes, labels, word indexes, page index, and the shared full-page image tensor.](../assets/layoutlm-process-09-advance.svg)


### Model

* Accepts as parameters:
  * `model_name` - name of the model
  * `num_labels` - number of classification labels
  * `id2label` - maping of output ID to BIO label
  * `label2id` - mapping of BIO label to output ID
  * `encoder` - optional backbone of model from the restored checkpoint
* For inference, it takes:
  * `input_ids` - The tokenizer’s numeric IDs. An OCR word can produce several IDs. The sequence also includes the start, end, and padding tokens.
  * `attention_mask` - 1 for every real token position, including special tokens and all pieces of a word. 0 for padding, so the backbone masks those positions in attention.
  * `bbox` - One box per text position, in `[left, top, right, bottom]` order on a 0–1000 page scale. All pieces of the same word get the same box. Special tokens and padding get fixed boxes.
  * `pixel_values` - The resized and normalized _full RGB page image_. 3 is the number of color channels. Windows from the same page use the same image, and a typical input size is `224 × 224`.
* Also introduces
  * Dropout layer
    * Helps reduce overfit
    * The backbone combines text, layout, and image information
    * During training, dropout randomly zeros some values in those feature vectors
    * During evaluation, it passes the vectors through unchanged.
  * Classification layer
    * Classifies given token feature vector into one score per possible label
    * The evaluation code then picks the highest-scoring label.

![LayoutLM forward pass from a dataset window through the backbone, text slice, dropout, and classifier to BIO label scores.](../assets/layoutlm-model-forward.svg)

## Experiments

### 24.11.2026

Fine-tuned `microsoft/layoutlmv3-base` for 20 epochs with batch size 16, a learning rate of `3e-05`, and up to 512 text positions per window. The split contained 4,217 training, 527 validation, and 528 held-out test documents. The trainer selected epoch 9 by exact entity F1 and evaluated that checkpoint on the test split. [Published ClearML run](https://app.clear.ml/projects/9ff23653e4e945c5a5915d49b304932a/tasks/27339b39511e43dfa75be5be31fb3f45/output/log)

#### Training curves

![Seaborn plots of training and validation loss and validation F1 across 20 epochs. Validation loss is lowest at epoch 5, and exact entity F1 is highest at epoch 9.](../assets/layoutlm-20261124-training.svg)

#### Main metrics

Epoch columns show training loss and validation scores. The test column shows the selected epoch 9 checkpoint on held-out documents.

| Metric | Epoch 1 | Epoch 5 | Epoch 9 | Epoch 20 | Held-out test |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training loss | 0.5428 | 0.0359 | 0.0206 | 0.0053 | — |
| Validation or test loss | 0.0893 | 0.0494 | 0.0576 | 0.0855 | 0.0682 |
| BIO word accuracy | 97.20% | 98.45% | 98.50% | 98.51% | 98.43% |
| Field-word micro F1 | 86.09% | 91.02% | 91.43% | 91.49% | 90.99% |
| Field-word macro F1 | 63.38% | 82.56% | 84.70% | 87.02% | 84.45% |
| Exact entity micro precision | 59.48% | 84.66% | 85.10% | 83.15% | 84.43% |
| Exact entity micro recall | 66.77% | 80.52% | 83.10% | 83.49% | 81.98% |
| Exact entity micro F1 | 62.91% | 82.54% | 84.09% | 83.32% | 83.19% |

#### Held-out test by entity

Exact entity F1 requires the correct field type and both ends of the word span within a text window. Support is the number of reference spans for that field. [Metric definition](../metrics.md#6-strict-entity-precision-recall-and-f1)

![Seaborn bar plot of held-out test exact entity F1 by field, with a reference line at 83.19% overall micro F1.](../assets/layoutlm-20261124-test-entities.svg)

| Entity | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Account number | 60.00% | 66.67% | 63.16% | 9 |
| Client address | 84.19% | 84.30% | 84.24% | 796 |
| Client name | 79.77% | 78.08% | 78.92% | 616 |
| Invoice date | 95.32% | 93.79% | 94.55% | 564 |
| Invoice number | 93.50% | 95.57% | 94.53% | 542 |
| Seller address | 86.75% | 78.15% | 82.23% | 888 |
| Seller name | 75.11% | 74.68% | 74.89% | 711 |
| Tax | 90.00% | 63.16% | 74.23% | 57 |
| Total | 78.39% | 75.49% | 76.91% | 567 |
| Micro avg | 84.43% | 81.98% | 83.19% | 4,750 |
| Macro avg | 82.56% | 78.88% | 80.41% | 4,750 |
| Weighted avg | 84.45% | 81.98% | 83.14% | 4,750 |

#### Summary

* Training loss fell from 0.5428 to 0.0053, while validation loss rose from its epoch 5 minimum of 0.0494 to 0.0855
* That gap is consistent with overfitting later in training
* Exact entity F1 peaked at **84.09%** on validation and reached **83.19%** on the held-out test
* Invoice date and invoice number both scored about 94.5% exact F1
* Account number scored 63.16% on just nine reference spans.

### 02.12.2026

#### Purpose and setup

The model returned `196,123.56` from page 1 of invoice `4e9a68446f1a4e249ca380e9`, but the reference total was `484,913.84` on page 2. The next test checked whether the model could learn the correct total from this invoice alone.

The run used `microsoft/layoutlmv3-base`, one shared BIO classifier, 100 epochs, batch size 2, learning rate `1e-5`, weight decay 0, warmup ratio 0, and 512 text positions per window. Both pages formed one batch, so each epoch gave one optimizer update. The learning rate decreased over the 100-update schedule.

Training and evaluation used the **same document**. This was a test of the training process, not a held-out test. Each page still had its own text window and image. The pages did not exchange information through model attention.

Source files: `data/interim/overfit-total-20261202-204630/config.json`, `history.csv`, and `analysis/target_word_history.csv`.

#### Training curves and results

![Loss decreases and entity F1 reaches 96.97%, but the correct total still has a low B-TOTAL probability after 100 epochs. Both training and evaluation use the same invoice.](../assets/layoutlm-20261202-overfit.svg)

| Metric | Epoch 1 | Epoch 76 | Epoch 100 |
| --- | ---: | ---: | ---: |
| Training loss | 3.1699 | 0.1001 | 0.0832 |
| Same-document evaluation loss | 2.8948 | 0.0764 | 0.0618 |
| Strict entity F1 | 0.00% | 96.97% | 96.97% |
| Document occurrence F1 | 0.00% | 34.48% | 34.48% |

At epoch 100, 313 of 314 evaluated words had the correct BIO label. The remaining error was the required total: `484,913.84` had reference label `B-TOTAL`, but the model predicted `O`. Its probability for `B-TOTAL` was **4.18%**, while its probability for `O` was **81.42%**. The other amount, `196,123.56`, was correctly labeled `O` with probability **99.18%**.

The reference total was present in the OCR, inside the expected annotation, and supervised as `B-TOTAL`. Hook reports showed no monitored nonfinite values, missing gradients, or zero weight updates. This reduced the evidence for a broken supervision mask or a failed optimizer update. It did not establish that the model had reached its capacity.

#### Problems and next test

High aggregate F1 hid one important field failure. With only 100 optimizer updates and a decreasing learning rate, the model still missed the total. The next test used a longer 500-update schedule at the same peak learning rate. It also kept per-word probabilities and token loss so that a high overall F1 could not hide the target error.

### 03.12.2026

#### 1. Repeat the one-document test for 500 epochs

This run used the same invoice and the same main settings as Wednesday. It started a new 500-epoch run; it did not continue the 100-epoch checkpoint. The longer decay schedule kept the learning rate higher during the early updates.

Source files: `data/interim/overfit_500/config.json`, `history.csv`, and `analysis/target_word_history.csv`.

![The 500-epoch test first reaches perfect entity F1 at epoch 95. The correct total probability then increases to 99.04%, while document occurrence F1 remains 40%.](../assets/layoutlm-20261203-overfit.svg)

| Metric | First perfect entity result: epoch 95 | Epoch 500 |
| --- | ---: | ---: |
| Training loss | 0.0230 | 0.0026 |
| Same-document evaluation loss | 0.0138 | 0.0011 |
| Strict entity F1 | 100.00% | 100.00% |
| Document occurrence F1 | 40.00% | 40.00% |
| Probability of `B-TOTAL` for `484,913.84` | 28.74% | 99.04% |

The correct total was labeled `B-TOTAL` from epoch 95 through epoch 500. The other amount remained `O` at the final epoch, with probability 99.96%. The saved best checkpoint was epoch 95 because later epochs tied its perfect entity F1. Thus, the final epoch's confidence must not be assigned to that saved checkpoint.

This test showed that the existing backbone and classifier could learn this total. It did **not** show that the model could select totals across unseen multi-page invoices. It also showed a separate reconstruction problem: even perfect BIO predictions gave only 40% occurrence F1 and no fully correct document JSON.

Captum used 16 integration steps. At epoch 500, the correct total's convergence error was about 18% of the explained score difference. The attribution ranking therefore needs a convergence check with more steps before use as evidence.

#### 2. Train on the full dataset with one shared BIO head

The full run used 10 epochs, batch size 16, learning rate `1e-5`, weight decay 0.01, warmup ratio 0.1, and 512 text positions. The accepted split contained **4,218 training, 526 validation, and 528 test documents**. Epoch 10 had the best validation entity F1.

| Metric | Validation, epoch 10 | Held-out test, epoch 10 |
| --- | ---: | ---: |
| Loss | 0.0564 | 0.0512 |
| Strict entity precision | 85.58% | 84.09% |
| Strict entity recall | 85.09% | 84.96% |
| Strict entity F1 | 85.33% | 84.52% |
| Field-word micro F1 | 91.42% | 91.73% |
| Field-word macro F1 | 79.22% | 79.85% |
| Document occurrence F1 | 45.65% | 46.06% |
| Complete candidate recall | 57.76% | 58.58% |
| All document fields correct after whitespace normalization | 1.33% | 1.14% |

Source files: `data/interim/full/config.json`, `split_manifest.csv`, `history.csv`, and `test_metrics.json`.

The test entity F1 was 1.33 percentage points above the 24 November result. However, the low complete-document score showed that correct spans did not always produce correct final values. One shared BIO sequence also forced overlapping names and addresses to compete for the same words.

#### 3. Change the labels, classifier, and document reconstruction

The next run kept the LayoutLMv3 backbone and changed the output representation and reconstruction:

| Change | Purpose |
| --- | --- |
| One independent O/B/I head for each field | Let one word belong to both a name and an address. Each field has its own softmax. |
| One annotation owner per word **per field** | Preserve overlapping membership between fields during preparation. Same-field occurrences still use one owner per word. |
| Separate occurrences with text, confidence, page, box, and source words | Keep addresses from different locations and pages separate. |
| Group nearby address fragments on the same page | Build a complete address candidate without joining every address in the document. |
| Accept any complete annotated reference value | Avoid rejecting a valid occurrence because another reference occurrence was stored first. |
| Select a total on its last candidate page | Prefer the highest-confidence total on the last page that has a total prediction. This remains a rule, not learned cross-page reasoning. |
| Save word, entity, occurrence, and JSON diagnostics | Distinguish model errors from reconstruction and reference-text differences. |

Independent heads predict name membership directly, so geometric name-to-address insertion is disabled for this mode. Address-fragment grouping remains active. Multiple accepted references change document-value evaluation; they do not directly improve BIO entity F1.

The initial multi-head run used 10 epochs, batch size 16, learning rate `1e-5`, 512 text positions, weight decay 0.01, warmup ratio 0.1, and seed 42. Preparation accepted **5,399 documents**: 4,319 training, 540 validation, and 540 test. It rejected 281 documents. The accepted cohort and split differed from the single-head run, so the results do not isolate the effect of the classifier change.

Source files: `data/interim/layoutlm_multihead/history.csv`, `split_manifest.csv`, and `diagnostics/test/document_metrics.jsonl`. The matching epoch-10 test metric summary is stored in `data/interim/layoutlm_last/test_metrics.json`.

#### 4. Training curves and later continuation

The multi-head run was later continued for 10 more epochs from saved weights. The continuation used a **fresh optimizer and learning-rate schedule**; it was not an exact resume of optimizer state. The same document split was retained. Continued training and configurable early stopping were added to the pipeline. Early stopping counts epochs without a strictly higher validation entity F1, and the trainer restores the best weights at completion.

![Separate loss plots for the single-head and multi-head runs, validation entity F1 through epoch 20, and multi-head document scores. The best validation entity F1 is 85.83% at epoch 19.](../assets/layoutlm-20261203-training.svg)

The continuation history is in `data/interim/layoutlm_last/history.csv`. The epoch-19 results below are follow-up results for this experiment, rather than a separate held-out test from Thursday.

| Metric | Multi-head validation, epoch 10 | Multi-head validation, epoch 19 | Multi-head test, epoch 10 |
| --- | ---: | ---: | ---: |
| Training loss | 0.0053 | 0.0029 | — |
| Validation or test loss | 0.0083 | 0.0088 | 0.0063 |
| Strict entity precision | 80.62% | 85.02% | 83.05% |
| Strict entity recall | 85.03% | 86.65% | 87.40% |
| Strict entity F1 | 82.77% | **85.83%** | **85.17%** |
| Field-word micro F1 | 91.33% | 91.89% | 93.26% |
| Field-word macro F1 | 75.64% | 85.22% | 76.88% |
| Document occurrence F1 | 57.59% | 59.64% | 60.48% |
| Complete candidate recall | 66.15% | 67.07% | 68.43% |
| All document fields correct after whitespace normalization | 9.07% | 9.63% | 10.37% |

On the same validation split, continued training increased entity F1 by **3.06 percentage points**, from 82.77% to 85.83%. Whole-document matching increased only from 49 to 52 of 540 documents. Validation loss reached its lowest value at epoch 13, then rose while entity F1 still improved. Monitor both measures; do not treat lower loss and higher F1 as the same result.

**The available test metrics and test diagnostics still belong to epoch 10. They do not measure epoch 19.** Fresh diagnostics and a test evaluation of the selected checkpoint are needed before reporting its test performance.

The multi-head loss averages independent field decisions, including an `O` decision for every field. Its loss scale and BIO accuracy are not directly comparable with the earlier single-head values. Strict entity scores also use separate field-window sequences. These label changes and different document cohorts prevent a controlled before-and-after claim.

#### Held-out test results by field

![Test entity F1 for the November baseline, Thursday's single-head run, and Thursday's multi-head epoch-10 checkpoint. Names improve in the multi-head results, while totals, tax, and invoice numbers remain weaker. The cohorts differ.](../assets/layoutlm-20261203-test-entities.svg)

| Entity | 24 November | 3 December, single head | 3 December, multi-head | Multi-head support |
| --- | ---: | ---: | ---: | ---: |
| Client address | 84.24% | 87.81% | 87.99% | 978 |
| Client name | 78.92% | 80.69% | 88.28% | 632 |
| Seller address | 82.23% | 85.77% | 85.01% | 1,033 |
| Seller name | 74.89% | 74.82% | 82.00% | 742 |
| Invoice number | 94.53% | 93.34% | 89.70% | 579 |
| Invoice date | 94.55% | 93.83% | 93.12% | 580 |
| Total | 76.91% | 79.50% | 72.35% | 578 |
| Tax | 74.23% | 66.23% | 56.91% | 61 |
| Account number | 63.16% | 0.00% | 0.00% | 7 |
| Overall micro F1 | 83.19% | 84.52% | 85.17% | 5,190 |

The multi-head test result has higher recall overall, and names are stronger. It does not improve every field. Account number has only seven reference spans in this test split, and tax has 61. Report support with their scores.

#### Remaining address problems and later reconstruction tests

Later offline tests replayed the saved epoch-10 predictions without retraining. A client gap of **6** median OCR word heights and a seller gap of **2** increased complete address matches from **393/895 (43.91%) to 410/895 (45.81%)**. On the validation split, these thresholds gave 355/898 matches, compared with 345/898 at gap 2 for both fields. The block-height limit stayed at 12 word heights. The field-specific thresholds were then set as code defaults.

These are complete address values, not invoice counts or BIO spans. Matching collapses whitespace but keeps case, punctuation, and spaces inside words significant. The test replay is a diagnostic result; repeated tests of thresholds on this split are not independent held-out evidence.

![The 485 remaining address mismatches are divided into six exclusive groups. Most involve annotation OCR versus reference differences or text formatting.](../assets/layoutlm-20261203-address-review.svg)

| Main mismatch group | Client | Seller | Total |
| --- | ---: | ---: | ---: |
| Annotation OCR differs from the reference | 133 | 135 | 268 |
| Selected text differs only in case, spacing, or punctuation under the diagnostic check | 73 | 66 | 139 |
| Model extraction fails, but gold labels recover a full value | 28 | 34 | 62 |
| A correct candidate exists but was not selected | 2 | 10 | 12 |
| Gold assembly fails, but annotation OCR matches | 0 | 3 | 3 |
| Prediction is missing, but gold labels recover a full value | 0 | 1 | 1 |
| Total mismatches | 236 | 249 | 485 |

The groups are exclusive. Selection errors are checked first, followed by formatting differences, model errors recoverable with gold labels, gold assembly errors, and remaining annotation-OCR differences. Formatting equivalence is only a diagnostic hint. It does not establish that the addresses have the same meaning.

For the annotation-OCR check, words inside the original reference box are reconstructed and compared with accepted reference values. A difference can come from OCR text, reading order, box coverage, or the reference itself. The 268 cases are not all proven OCR-engine errors. Gold replay is also not a fixed model-performance limit.

Detailed evidence is stored in `data/interim/layoutlm_multihead/analysis/address_mismatch_groups/mismatches_by_reason.json`. Each case includes document ID, accepted reference values, selected value, model candidates, gold candidates, and annotation OCR.

#### Remaining total problems

The epoch-10 test had 508 documents with a reference total. The selected total matched in **364 cases (71.65%)**. A correct complete candidate existed in 385 cases. The failures were split as follows:

| Failure group | Documents | Next check |
| --- | ---: | --- |
| Correct candidate exists but selection is wrong | 21 | Inspect competing amounts, candidate confidence, and page selection. Eleven cases involve the last-candidate-page rule; ten involve confidence ranking. |
| Gold labels recover the total, but model candidates do not | 76 | Inspect the target word labels, supervision masks, window context, and all O/B/I probabilities. In 36 of these cases there is no total candidate. |
| Annotation OCR differs from the reference | 47 | Check the original image, OCR amount, annotation coverage, and numeric format. |

The report is `data/interim/layoutlm_multihead/analysis/field_diagnostics/review.json`. Removing the last-page rule is not a general fix: replaying that change fixed some test cases but caused a validation regression. A missing candidate cannot be fixed by selection alone.

#### Next steps

1. Export fresh epoch-19 predictions and diagnostics. Use validation data to choose reconstruction settings, then evaluate the selected checkpoint once on the held-out test split.
2. Investigate the 36 missing gold-recoverable totals first. Check the exact target words and competing amounts, then test a representative subset with the existing hooks. Save all O/B/I probabilities because the normal word report stores only the winning probability.
3. Review the other total extraction and selection errors separately. Test changes to labels, optimization, or candidate selection one at a time on a fixed split.
4. Review a sample of the 268 address OCR/reference differences. Separate text-recognition errors, word-order errors, box-coverage errors, and reference differences before choosing a fix. Keep strict matching and any relaxed comparison as separate reported metrics.
5. Improve address occurrence boundaries and selection for the recoverable cases. Preserve separate locations and pages, and check regressions when increasing grouping gaps. More training alone cannot repair missing OCR text or a wrong reference.

Use the following address groups to plan the checks. These are the **485 remaining mismatched address fields** in the later replay of epoch-10 test predictions, with client gap 6 and seller gap 2. Each field appears in one group only. Repeat the checks with fresh predictions before changing training settings.

| Address mismatch reason | Client | Seller | Total | Next check |
| --- | ---: | ---: | ---: | --- |
| Annotation OCR differs from the reference | 133 | 135 | 268 | Compare the image, original annotation box, OCR words, and reference. Separate recognition, reading-order, box-coverage, and reference differences. |
| Selected text differs only in case, spacing, or punctuation under the diagnostic check | 73 | 66 | 139 | Inspect the text differences. Keep strict scores and any normalized scores separate; check that normalization does not hide a wrong address. |
| Model extraction fails, but gold labels recover a full value | 28 | 34 | 62 | Compare predicted and gold word labels, missing words, span boundaries, and window context. |
| A correct candidate exists but was not selected | 2 | 10 | 12 | Compare candidate confidence and occurrence locations. Test selection changes on validation data. |
| Gold assembly fails, but annotation OCR matches | 0 | 3 | 3 | Trace source words through BIO decoding and address grouping. Check for joined separate occurrences or fragments left apart. |
| Prediction is missing, but gold labels recover a full value | 0 | 1 | 1 | Check the address head's O/B/I probabilities, supervision mask, and input window. |
| Total | 236 | 249 | 485 | Track fixes and regressions by group on a fixed document set. |

### 06.12.2026

* [Full report](../reports//layoutlmv3-base_2026-12-06.md)

#### What was changed

The 6 December update replaced the independent per-field heads with a three-group factorized classifier (`grouped_bio_v1`) and tightened evaluation and reconstruction across the pipeline:

| Change | Purpose |
| --- | --- |
| Three-group factorized BIO heads (`grouped_bio_v1`) | Separate party names (`CLIENT_NAME`, `SELLER_NAME`), party addresses (`CLIENT_ADDRESS`, `SELLER_ADDRESS`), and core/monetary fields (`INVOICE_NUMBER`, `INVOICE_DATE`, `ACCOUNT_NUMBER`, `TAX`, `TOTAL`, plus auxiliary `AMOUNT_NET` and `AMOUNT_DUE` supervision) so names and addresses do not compete while mutually exclusive fields share a softmax. |
| Summed per-head NLL loss (`token_loss`) | Sum active per-head losses instead of dividing by the head count so per-head gradients are not diluted. |
| Differential head learning rate (`classifier_lr_multiplier=5.0`) and `O` weight (`background_weight=0.35`) | Counter `O`-class dominance on sparse fields (`TAX`, `ACCOUNT_NUMBER`, `TOTAL`). |
| Overlapping sliding windows (`window_stride=128`) | Keep left context for boundary spans without duplicating token supervision. |
| Vendor-grouped official split (`use_official_split=True`) | Hold out official DocILE `val` (`479` documents) as `test` and partition official `train` by normalized seller name (`4,421` train / `494` val, `0.0%` train-to-val vendor overlap vs. `69.7%–75.2%` in earlier random splits). |
| `xy-cut-v2` and updated total/address reconstruction | Widen horizontal XY-cut gaps, merge line-local currency+amount fragments (`TotalCandidateMerger`), cluster totals by canonical amount (`TotalSelector`), and block vertical address merges across new-party headers (`Remit To`, `Bill To`, `P.O. Box`). |
| Spatial and type-aware evaluation metrics | Report `spatial_occurrence_f1`, `normalized_document_accuracy`, and `ANLS` alongside strict whitespace matching. |

#### How it was trained

Raw DocILE `trainval` (`5,680` documents) was re-preprocessed with `xy-cut-v2` and `grouped` supervision (`5,394` accepted, `286` rejected, `6,950` page records). `microsoft/layoutlmv3-base` was trained for `10` epochs on CUDA with `batch_size=16`, `max_length_tokens=512`, `window_stride=128`, `learning_rate=3e-05` (`1.5e-04` on classifier heads), `weight_decay=0.01`, `warmup_ratio=0.1`, `background_weight=0.35`, `use_official_split=True`, and `random_seed=42`.

Source files: `data/interim/layoutlm_grouped_20261206_201354/output/config.json`, `history.csv`, `split_manifest.csv`, `test_metrics.json`, and the detailed analysis in [layoutlmv3-base_2026-12-06.md](../reports/layoutlmv3-base_2026-12-06.md).

#### Results (Epoch 6 Best Checkpoint, Held-Out Official Test `n = 479`)

Every primary validation metric peaked at **epoch 6** (`validation_loss=0.0804`, `validation_entity_f1=82.72%`, `validation_spatial_occurrence_f1=79.48%`, `validation_normalized_document_accuracy=23.08%`), after which epochs 7–10 overfit training vendor layouts (`validation_loss=0.1051` at epoch 10).

| Metric | Validation, epoch 6 | Held-out test, epoch 6 | 3 December test (random split, epoch 10) |
| --- | ---: | ---: | ---: |
| Strict entity precision | 79.77% | 80.20% | 83.05% |
| Strict entity recall | 85.88% | **87.09%** | 87.40% |
| Strict entity F1 (micro) | 82.72% | 83.50% | 85.17% |
| Strict entity F1 (macro) | — | **81.10%** | 72.82% |
| `subtotal.total` document WS accuracy | — | **81.80%** (`88.09%` norm) | 71.65% |
| `subtotal.tax` document WS accuracy | — | **81.58%** (`92.11%` norm) | 55.56% |
| `ACCOUNT_NUMBER` strict F1 (`n=9`) | — | **63.64%** | 0.00% |
| Document occurrence F1 / Spatial F1 | 61.74% / 79.48% | 57.92% / **78.59%** | 60.48% / — |
| Complete-document accuracy (Exact / WS / Norm) | — / 12.75% / 23.08% | 3.76% / 9.60% / **18.37%** | 4.81% / 10.37% / — |

- **Why overall micro F1 is lower than the 3 December split**: The 3 December validation/test splits shared `69.7%–75.2%` of seller templates with `train`, whereas this run has `0.0%` train-to-val vendor overlap and `58.3%` on official `test`. At the same time, `background_weight=0.35` increased recall (`87.09%`) at the expense of precision (`80.20%`, `640` `extra` false positives vs. `285` `missed` spans), while **macro entity F1 rose `+8.28 pp`** and Head 2 achieved **`0` cross-field `wrong_field` errors**.
- **Addresses**: Spatial localization is strong (`90.07%` spatial F1 on `client_address`, `86.96%` on `seller_address`), and `83.7%` of `client_address` errors are formatting or frozen-OCR differences (`ANLS >= 0.90`). Remaining model/selection gaps are `27` `seller_address` selections of remittance `P.O. Box` blocks over street addresses and `234` `CLIENT` <-> `SELLER` swaps on 3-party agency invoices.

#### Next steps

1. **Tune selection rules on validation predictions (no retraining)**: Prefer street addresses over `P.O. Box` / `Remit To` blocks when multiple `seller_address` candidates exist (`27` test selection errors), penalize date-range strings in `invoice_date` selection (`11` errors), and tune minimum confidence gates for absent fields (`unexpected` predictions).
2. **Re-balance precision and recall on the official split**: Train with `--background-weight 0.65` (or `0.50`), `--classifier-lr-multiplier 2.0`, and `--early-stopping-patience 3` to cut `extra` false positives (`640` spans) and stop post-epoch-6 overfitting.
3. **Resolve `CLIENT` vs. `SELLER` role swaps**: Evaluate `address_name_gap_ratio` and letterhead/anchor cues on validation data to reduce the `234` cross-party swap errors.

### 07.12.2026

#### What was changed

The 7 December run (`layoutlm_grouped_v2_20261207_102745`) trained on the **exact same preprocessed dataset and vendor-disjoint official split** (`4,421` train / `494` val / `479` test) as 6 December, isolating anti-overfitting regularization and `prediction_contract` v3 selection rules:

- **Stage 1 regularization & optimization**: Added training-only `bbox_jitter=8` and `classifier_dropout=0.20`; switched to `lr_scheduler=cosine` with `learning_rate=2e-05`, `classifier_lr_multiplier=2.5` (head LR `5e-05`), `weight_decay=0.02`, `background_weight=0.60`, and `early_stopping_patience=3`.
- **Stage 2 selection (`prediction_contract` v3)**: Added street-over-remittance `seller_address` ranking (`-0.10` penalty with visual-line upper-context grouping), single-date preference over billing ranges in `invoice_date` (`-0.20` penalty), and `min_selection_confidence=0.45`.

Full report and diagnostic plots: [layoutlmv3-base_2026-12-07.md](../reports/layoutlmv3-base_2026-12-07.md).

#### Results (Epoch 8 Best Entity-F1 Checkpoint vs. 06.12.2026 Epoch 6, Identical `n = 479` Test Split)

| Metric | 06.12.2026 (`v1`, epoch 6) | 07.12.2026 (`v2`, epoch 8) | Delta (`v2 - v1`) |
| --- | ---: | ---: | ---: |
| Strict entity precision | 80.20% | **82.70%** | **+2.50 pp** |
| Strict entity recall | 87.09% | 86.30% | -0.79 pp |
| Strict entity F1 (micro / macro) | 83.50% / 81.10% | **84.46% / 81.74%** | **+0.96 / +0.64 pp** |
| Field-word F1 (micro / macro) | 90.81% / 87.35% | **91.44% / 87.94%** | **+0.63 / +0.59 pp** |
| `TOTAL` strict entity F1 (precision) | 77.85% (70.93%) | **79.89% (75.96%)** | **+2.04 pp (+5.03 pp)** |
| `CLIENT_NAME` strict entity F1 (precision) | 83.65% (81.66%) | **85.47% (87.12%)** | **+1.82 pp (+5.46 pp)** |
| `invoice.seller_address` WS / Normalized acc | 34.78% / 48.10% | **38.04% / 55.71%** | **+3.26 / +7.61 pp** |
| `invoice.invoice_date` WS / Normalized acc | 84.71% / 87.38% | **85.68% / 88.83%** | **+0.97 / +1.46 pp** |
| Spatial occurrence F1 / Fuzzy occurrence F1 | 78.59% / 69.72% | **79.12% / 70.52%** | **+0.53 / +0.80 pp** |
| Layer-2 selection errors / `extra` span FPs | 84 / 640 | **59 / 493** | **-25 / -147** |
| Complete-document Normalized JSON accuracy | **18.37%** (val ep 6: 23.08%) | 17.75% (val ep 5: **24.70%**, ep 8: 19.64%) | -0.62 pp |

### Invoice inference

Use `predict layoutlm` for body fields, line items, or both.
`INFERENCE_RENDER_DPI=300` controls the shared PDF render for OCR pages.
`INFERENCE_DIGITAL_RENDER_DPI=150` sets the separate render resolution for
eligible born-digital pages. The frozen checkpoints use a `224 x 224` model
input. The service validates the image processor size when it loads the
checkpoint. Predictions use the `layoutlm-inference-v2` contract. Monetary
fields use canonical two-decimal strings, and `subtotal.currency` reports an
ISO-4217 code, a detected currency symbol, or `null`. Traces include an
`ocr` block with raw OCR word confidence scores and cache provenance. See the
[inference settings and CLI examples](../cli.md#predict-with-layoutlm)
and the [operator runbook](../plans/layoutlm-paddleocr-inference-v2.md#5-operator-runbook).

#### PDF text extraction pipeline

`InvoiceAttachmentPreprocessor` uses two extraction tiers for each page when
`docile_raw` is unset and `PdfPageCache.render` and
`PaddleOCRDetector.detect_rendered` are not patched:

1. `PdfDigitalTextExtractor` reads vector words with PyMuPDF.
2. `PaddleOCRDetector` reads raster pages with PaddleOCR.

In `INFERENCE_PDF_TEXT_MODE=auto` (default), a page uses PyMuPDF only when
all four guards pass:

* The page has at least `INFERENCE_DIGITAL_MIN_WORDS` (`10`) non-whitespace
  words.
* Its largest clipped raster image covers less than
  `INFERENCE_DIGITAL_MAX_SINGLE_IMAGE_COVERAGE` (`0.25`) of the page.
* Its summed clipped raster images cover less than
  `INFERENCE_DIGITAL_MAX_TOTAL_IMAGE_COVERAGE` (`0.35`) of the page.
* At most `0.02` of its tokens contain U+FFFD or ASCII control characters.

The raster guards reject scanned pages with legacy OCR overlays. Rotated pages
use `page.rotation_matrix` and upright page dimensions so their boxes align
with rendered images. Eligible pages report `source="pymupdf"`. Ineligible
pages report `source="paddleocr"` and use PaddleOCR. A hybrid PDF merges both
sources in page order: LayoutLM renders digital pages at `150` DPI for its
`224 x 224` image inputs and renders OCR pages at `300` DPI. The document
reports `ocr_source` as `"pymupdf"`, `"paddleocr"`, or `"hybrid"`, and each
`ocr_pages` record includes `"source"`.

Set `INFERENCE_PDF_TEXT_MODE=ocr_only` to disable the vector fast path. Set
`INFERENCE_PDF_TEXT_MODE=digital_only` to bypass the word-count and raster
guards, keep the garbled-token guard, and skip startup OCR warmup. When
`--docile-raw` or `docile_raw` is set, the service uses dataset OCR and skips
both extraction tiers.

PaddleOCR uses batched recognition with `PADDLEOCR_REC_BATCH_SIZE=32`, a
maximum detection side length of `PADDLEOCR_DET_LIMIT_SIDE_LEN=960`, and
CUDA precision `PADDLEOCR_PRECISION=fp16` by default. `PaddleWordSplitter`
regroups `return_word_box` sub-word pieces into whitespace-delimited
`rec_texts` tokens with union bounding boxes, so values such as `$3,966.00`
and `1,586.40` stay intact. If sub-word characters diverge from `rec_texts`,
the splitter falls back to its existing box behavior.

`PADDLEOCR_PROFILE` selects named OCR defaults: `default` keeps the server
models, textline orientation, and HPI off; `server_fast` disables textline
orientation and enables HPI; `mobile_fast` also selects `200` DPI render and
the `PP-OCRv5_mobile_det` and `PP-OCRv5_mobile_rec` models. See
[the CLI reference](../cli.md#predict-with-layoutlm) for how flags,
shell variables, and `.env` settings interact.
`./infra/scripts/layoutlm/predict.sh` and `predict_items.sh` bootstrap missing
system packages (`INSTALL_LINUX_PACKAGES=auto|1|0`), PaddleOCR and HPI
packages (`INSTALL_OCR_PACKAGES=auto|1|0`), ClearML inputs, and PaddleOCR
weights (`DOWNLOAD_OCR_MODELS=0|1`). Use `--docile-test` for the held-out
test bundle and `--docile-val` for the internal validation PDFs staged with
`datasets stage-pdfs --split val`.

Use `PADDLEOCR_ENABLE_HPI=true`, `PADDLEOCR_USE_TEXTLINE_ORIENTATION=false`,
and the mobile `PADDLEOCR_DET_MODEL_NAME` and `PADDLEOCR_REC_MODEL_NAME` for
high-performance inference on upright pages. The CLI exposes the same settings
as `--ocr-profile`, `--pdf-text-mode`, `--digital-render-dpi`,
`--digital-min-words`, `--ocr-rec-batch-size`, `--ocr-det-limit-side-len`,
`--ocr-precision`, `--ocr-det-model-name`, `--ocr-rec-model-name`,
`--ocr-enable-hpi`, and `--ocr-textline-orientation`. Pre-download weights with
`python -m commands.cli models download-paddleocr`.

Warm batches accept repeated `--pdf` options or `--pdf-dir`, write per-invoice
results under `--output-dir`, and can record startup, invoice, and summary
JSONL timings with `--benchmark-output`. A consumer can attach the same hooks
with an `InferenceObserver` passed to `from_settings`; use component and step
labels, not `document_id`, for Prometheus metrics.

Create the service once per Kafka or API worker. Reuse it for each invoice.

```python
from pathlib import Path

from app.config import get_settings
from app.extraction.layoutlm.inference import LayoutLMInferenceService

service = LayoutLMInferenceService.from_settings(get_settings())
prepared = service.prepare_attachment(Path("/tmp/invoice.pdf"))
invoice = service.predict_prepared(prepared)
```

The grouped BIO CRF uses parallel associative prefix scans in the max-plus
and log-sum-exp semirings. This reduces the CRF decode and marginal path from
`O(L)` sequential token loops to `O(log L)` strides while preserving exact
Viterbi paths and `float32` marginal posteriors. The CUDA forward pass uses
`INFERENCE_USE_FP16=true` autocast and casts logits to `float32` before CRF
decoding. The span decoder groups and deduplicates records without building a
`pandas.DataFrame`.

Live page preparation renders RGB `numpy` arrays in memory and passes them to
`PaddleOCRDetector` and `LayoutLMv3ImageProcessor` without PNG round-trips.
Set `INFERENCE_CACHE_IMAGES=false`, `INFERENCE_WARMUP_OCR=true`, and
`INFERENCE_USE_FP16=true` for Kubernetes pods. OCR warmup loads PaddleOCR and
runs one `64 x 64` RGB pass during `LayoutLMInferenceService.from_settings`,
so `StartupBenchmarkRecord.steps_ms` contains
`PaddleOCRDetector.warmup` and the first invoice does not load the backend.
Bake PaddleOCR weights into the container image and set
`PADDLE_PDX_CACHE_HOME=/opt/models/paddlex` and
`PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True` to avoid runtime downloads.
Set `PADDLEOCR_DEVICE=auto` or `cuda` so `--device` propagation selects CUDA
when available.

Recommended Kubernetes pod environment settings:

```text
PADDLE_PDX_CACHE_HOME=/opt/models/paddlex
PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
INFERENCE_WARMUP_OCR=true
INFERENCE_CACHE_IMAGES=false
INFERENCE_USE_FP16=true
INFERENCE_DEVICE=cuda
INFERENCE_PDF_TEXT_MODE=auto
INFERENCE_RENDER_DPI=200
INFERENCE_DIGITAL_RENDER_DPI=150
PADDLEOCR_DEVICE=cuda
PADDLEOCR_USE_TEXTLINE_ORIENTATION=false
PADDLEOCR_DET_MODEL_NAME=PP-OCRv5_mobile_det
PADDLEOCR_REC_MODEL_NAME=PP-OCRv5_mobile_rec
PADDLEOCR_REC_BATCH_SIZE=32
PADDLEOCR_PRECISION=fp16
PADDLEOCR_ENABLE_HPI=true
```

Keep `INFERENCE_RENDER_DPI=300` as the default unless validation accepts
`200` with the mobile OCR profile. For `INFERENCE_PDF_TEXT_MODE=digital_only`,
the service skips startup OCR warmup.

### Frozen line-item results

The frozen `v5` run `layoutlm_items_v5_20261222_190411_2` was published
as `layoutlmv3-items-best`. It recorded strict entity F1 of `0.8106`,
macro F1 of `0.8184`, spatial occurrence F1 of `0.7456`, and description
ANLS of `0.7631`. Its bipartite row F1 was `0.5126`, or `0.5167` with
`accounting_v2`. The external BERT gate remains unmeasured.
See the [Dec 22 benchmark](../reports/layoutlmv3-base_2026-12-22.md#run-1-layoutlm_items_v5_20261222_190411_2-published-as-layoutlm_items_final_published).

The Dec 19 run evaluated the Dec 18 epoch 10 weights. It found complete
matches for 928 of 1,778 reference rows. Of 433 invoices, 174 passed every
row check. The
test IDs have been used in earlier evaluations. Internal validation shares
zero vendor keys with train. Official test shares 109 vendor keys with train.
See the [Dec 19 report](../reports/layoutlmv3-base_2026-12-19.md#run-1-layoutlm-items-dec18-v5-20261219_213659)
and [analysis handoff](../reports/assets/layoutlmv3-base_2026-12-19/run_1_layoutlm-items-dec18-v5-20261219_213659/analysis_handoff.json).

| Metric | Dec 19 | Target | Gap |
| --- | ---: | ---: | ---: |
| Mean document row F1 | 50.82% | 73.00% | 22.18 pp |
| Description mean ANLS | 75.77% | 88.00% | 12.23 pp |
| Spatial occurrence F1 | 74.29% | 83.00% | 8.71 pp |
| Strict entity F1 | 81.09% | 83.00% | 1.91 pp |
| Description F1 | 76.19% | 78.00% | 1.81 pp |
| Numeric entity F1 | 83.64% | 85.00% | 1.36 pp |

The required 5.00 pp strict F1 lead over BERT items is open. Use a
validation-selected BERT item result with identical held-out IDs, OCR, four
public fields, and equivalent strict span support and metric definitions.
Record any mismatch before comparing F1.

The Dec 17 epoch 10 run `layoutlm_items_v3_20261217_193902` stays the control.
The Dec 18 run `layoutlm_items_v3_20261218_120411` stays a separate repeat.
Single-anchor BIO description preservation improved both exports on the
same 450 validation invoices.

| Source | Mean document row F1 | Complete matches | Paired gain and 95% interval | Documents improved / declined |
| --- | ---: | ---: | ---: | ---: |
| Dec 17 | 44.05% → 46.66% | 1,097 → 1,140 | +2.61 pp [+1.40, +3.99] | 20 / 0 |
| Dec 18 | 43.73% → 46.31% | 1,127 → 1,170 | +2.57 pp [+1.39, +3.92] | 20 / 0 |

These exports use cutoff 0.35. The Dec 18 source checkpoint uses 0.40.
The confirmed-net omission is a separate, opt-in validation trial. The
current decoder policy stays in use.

The source checkpoint SHA-256 is
`cf86c7a222564fa5efbaeb0469714caff66be1666278d39fb9228cd459506d37`.
The reserialized Dec 19 evaluation checkpoint SHA-256 is
`ccc54270a4d1233abca3b21adca8f498f4c11caa64c41700efa844f52d82d137`.
All 223 model state entries matched. The supplied invoice
JSON names ClearML model
`58385186c719468cadc5f5e13386e996`. Its connection to the local checkpoint
is unverified.

On training invoice `00134dd365a24343b35b78c6`, the 215 embedded PDF words
include corrupt prices. The 175 DocILE words recover the description and
unit price. The right-hand `21,000.00` still maps to public O with strong
`ITEM_AMOUNT_NET` evidence. The gross amount remains absent. Of 3,780
validation values with embedded text, 235 passed only with DocILE OCR and
49 passed only with embedded text. The Dec 19 analysis matched all
120,945 epoch 10 head 0 words and boxes on the 450 Dec 18 validation
invoices. The benchmark already uses DocILE OCR. The input audit measures
input equality.

Among 917 failed test values, 481 have usable OCR with no matching
prediction, 244 have a match elsewhere, and 192 fail the OCR or parsing
check. The grouping estimate of 244 counts rows using a separate measure.
Keep the 192 cases and the 44 unparseable references available for the mT5
comparison. The v6 trial uses validation exports only.

### Line-item validation and reporting

The `items-v6.KfUTPL` audit used ClearML model
`58385186c719468cadc5f5e13386e996`. Its checkpoint matches the December 18
repeat byte for byte (SHA-256 prefix `cf86c7a22256`).

The December 21 v4 epochs 8 and 10 scored 46.96% and 47.16% row F1 and
74.76% and 75.43% description mean ANLS on the same 450 validation
documents with zero CRF `O` bias. Both beat the December 17 validation
control on those measures. On held-out test data, the calibrated v4
checkpoint used bias `[-0.4, -0.4, 0.0]` and confidence cutoff `0.40`.
The calibrated v4 checkpoint had 6.75 percentage points lower gross amount
recall and 64 more missed total-price cells than the December 18 v3 checkpoint
on the held-out test split. Negative bias
increased the `O` emission in both Viterbi decoding and marginal
probability calculations, which reduced confidence in surviving spans. See
the [December 21 v4 report](../reports/layoutlmv3-base_2026-12-21.md#run-2-layoutlm_items_v4_20261221_115859).

Line-item Viterbi decoding uses the configured `O` bias. Span confidence
uses marginals with negative bias values set to zero. Calibration compares
the initial bias, the search result, and half of the search result at their
best confidence thresholds. A changed bias must improve the validation
hybrid score `0.35 * spatial_occurrence_f1 + 0.65 * bipartite_row_f1_2d`
and gain at least `0.010` mean document row F1. The lower bound of the
paired 95% bootstrap interval must be above zero (1,000 resamples,
seed 42). Each of entity F1, spatial occurrence F1, row F1, and
description mean ANLS can drop by at most `0.005`.

Use `evaluate layoutlm --validation-only` or `VALIDATION_ONLY=1` in
`evaluate_items.sh` to select the Stage A checkpoint. Use
`CALIBRATE_VALIDATION=1` to fit the inference settings before scoring.
See the [CLI workflow](../cli.md#layoutlm-line-item-evaluation-and-preparation) for the
prepared Parquet and the single held-out publication step.

The v4 grouped schema adds optional tax-footer supervision. Use
`--recover-partial-train` to expand the training cohort while keeping the
strict validation and test cohorts. The expanded training manifest is
incomparable to the strict full manifest.

The v3 to v4 comparison triggered the plateau at a score change of
`-0.0014` against the minimum `+0.010`. Use the one post-plateau
training run for v5 after Stage A recovery. Line-item training defaults to
an unweighted `O` loss (`1.0`). Invoice Body retains the grouped
`(0.60, 0.60, 0.60)` default. Keep the strict 4,890-document cohort
(4,007 train, 450 validation, 433 test) for the v5 comparison.

Promote v5 only if its validation hybrid score is higher than the Stage A
winner's and either entity F1 or row F1 gains at least `0.010`. Each
companion metric can drop by at most `0.005`. Score the held-out test
and publish v5 once if it passes. After v5, the mandatory
`max_tuning_iterations_after_plateau == 1` gate freezes LayoutLMv3 line
items regardless of the promotion result. Continue with the mT5 line-item
track. See the [benchmark invariants](../definitions_of_done.md#shared-benchmark-invariants).

The companion metric `bipartite_row_f1_2d_accounting_v2` treats a trailing
minus or enclosing parentheses as a negative amount. The primary
`bipartite_row_f1_2d` metric keeps its original parsing rules.
