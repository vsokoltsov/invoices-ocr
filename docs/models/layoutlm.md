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

## Optional model debugging with hooks and Captum

Set `--model-debug-dir` to enable training hooks and selected-word reports.
It is independent of `--diagnostic-dir`. Empty disables model debugging.
Set `--captum-steps 16` to add text attribution, or leave it at zero for hooks
and word predictions only. Run `uv sync` after pulling these changes.

Use both pages of one invoice for a memorization experiment:

```bash
uv run --env-file .env python -m commands.cli train layoutlm \
  --document-ids 4e9a68446f1a4e249ca380e9 \
  --overfit \
  --num-epoch 20 \
  --batch-size 2 \
  --learning-rate 1e-5 \
  --warmup-ratio 0 \
  --weight-decay 0 \
  --output-dir ./data/interim/overfit-total \
  --checkpoint-path ./data/interim/overfit-total/best.pt \
  --model-debug-dir ./data/interim/overfit-total/model_debug \
  --debug-words '196,123.56' '484,913.84' \
  --debug-max-samples 2 \
  --captum-steps 16
```

This example uses dataset and image paths from `.env`, including ClearML URIs.
It starts from `--model-name`, not a previous run's `best.pt`. Use
`pipeline layoutlm` with the same model options to run through ClearML.
The training stage uploads reports as `layoutlm_model_debug`, including overfit
runs that skip held-out evaluation and model publication. Completed normal runs
also include the directory in model publication.

Structured files are shared across epochs under `--model-debug-dir`. Each JSON
Lines record and CSV row has an `epoch` field. Only HTML uses an epoch folder.

| File | Contents | What to check |
| --- | --- | --- |
| `parameter_audit.json` | Parameter names, trainability, optimizer membership, and monitored names. | Intended trainable parameters must belong to the optimizer. |
| `training_hooks.jsonl` | Activation checks, gradient norms before and after clipping, learning rates, and selected weight changes per training step. | Missing or nonfinite gradients, zero learning rates, and weights that do not change. |
| `word_debug.jsonl` | One record per selected validation word and epoch, with source positions and boxes, masks, labels, all label probabilities, per-token loss, window contents, and optional Captum results. | Correct labels, decreasing target-word loss, and increasing probability of the expected field. |
| `debug_config.json` | Shared word selection and Captum settings. | Requested words and target limit. |
| `debug_epochs.csv` | Number of selected word records and Captum steps per epoch. | Epochs with no matching words. |
| `visualizations/epoch_NNN/word_attributions.html` | Captum contributions highlighted in reading order. | Words that support or oppose the target field relative to O. |

Hooks monitor the classifier, word embeddings, and output projections in the
first and last encoder layers. Weight snapshots omit the large embedding table.
The parameter audit is written once. Changes to optimizer membership or
trainability are appended as `parameter_audit_change` events in the hook log.
Hooks observe tensors without changing gradients or optimizer settings. They
are removed after each training epoch, including failures. JSON Lines records
are flushed as events occur, so partial diagnostics remain after a failure.
Nonfinite norms are saved as `null`, with finite flags for the tensor and norm.

Word reports run after validation and before the next training epoch. For overfit
runs, these are the same source documents as training. For normal training,
these are validation documents. Exact `--debug-words` matching uses OCR words,
not substrings or a phrase spread across several words. Without this option,
the debugger selects gold B-TOTAL and I-TOTAL words. `--debug-max-samples` bounds
the number of word occurrences per epoch. An empty report means no selected
word was found. Continuation subtokens are not separate attribution targets.

Captum uses `LayerIntegratedGradients` on word embeddings. It explains the target
BIO label logit minus the background O logit at a selected token. A supervised
non-O word uses its gold BIO label. A requested O or ignored word uses B-TOTAL
when available, otherwise label 1. This compares the missed total and the
incorrect total against background classification.

The baseline replaces text embeddings with padding-token embeddings. Start and
end tokens, padding, image, boxes, attention masks, and position IDs stay fixed.
Contributions are summed across embedding dimensions and across pieces of an OCR
word. Positive values support the target field over O; negative values oppose it.
These contributions do not explain image or layout influence and are not proof
of causation. Color strength is scaled within each explanation; it is not a
probability and cannot be compared directly across explanations.

JSON includes `input_score`, `baseline_score`, `attribution_sum`, and
`convergence_delta`. A large absolute delta means the numerical approximation
needs review. Increase `--captum-steps` and check whether results stabilize.
Attribution uses evaluation mode with gradients enabled for the explanation.
It does not update parameters or clear training gradients. Direct access to
cached windows avoids advancing the training loader's shuffle. Start with a
small document subset and a small target limit because attribution adds work
for each selected word after every epoch.

Use a fresh directory for each run. Appending does not replace records with the
same epoch. Read selected words with `pd.read_json(path, lines=True)` and filter
the `epoch` column. Validation inspection also uses combined CSV and JSON Lines
files. Its images are under `--diagnostic-dir/visualizations/epoch_NNN/overlays/`.
