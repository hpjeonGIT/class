# Mathematics Behind LLMs, Transformers and Modern Computer Vision
- Instructor: Patrik Szepesi

## Section 1: Course Overview

### 1. What we are going to Cover in Natural Language Processing

### 2. What we are going to cover in computer vision

### 3. Mathematics behind backpropagation course

### 4. Course Resources
- https://github.com/patrikszepesi/LLM_course/tree/main/Images-and-Visuals-from-the-Course
- https://github.com/patrikszepesi/META-SAM-course/tree/main/coursePDFs
- https://github.com/patrikszepesi/backpropagation-course

## Section 2: Tokenization and Multidimensional Word Embeddings

### 5. Introduction to Tokenization
- Tokenization: producing token ids
  - Classificatino of words
  - Subword tokenization for unknown words
- Embeddings: producing matrix of floating numbers
  - By embedding function
- BERT, DistilBERT for english
- mBERT for multi-language

### 6. Tokenization in Depth
- Input sentence: "I love dogs."
  - Tokenization: ["I", "love", "dogs", "."]
  - Adding speical tokens: ["[CLS]", "I", "love", "dogs", ".", "[SEP]"]
  - Converting to token ids: [ 101, 1045, 2293, 3988, 1012, 102]
  - Padding: [ 101, 1045, 2293, 3988, 1012, 102, 0, 0, 0, ...]
    - If too long, tokens will be truncated
  - Creating attention masks: [ 1,1,1,1,1,1, 0,0, ...]
  - Generating token type ids: [ 0,0,0,0,0,...]
    - Used when multiple sentences exist
- Input sentence: "I love dogs. Dogs are great."
  - Tokenization: ["I", "love", "Dogs", ".", "dogs", "are", "great", "."]
  - Adding speical tokens: ["[CLS]", "I", "love", "dogs", ".", "[SEP]", "Dogs", "are", "great", ".", "[SEP]"]
  - Converting to token ids: [ 101, 1045, 2293, 3988, 1012, 102, 3899, 2024,2307,1012,102]
  - Padding: [ 101, 1045, 2293, 3988, 1012, 102, 3899, 2024,2307,1012,102, 0, 0, 0, ...]
  - Creating attention masks: [ 1,1,1,1,1,1,1,1,1,1,1, 0,0, ...]
  - Generating token type ids: [ 0,0,0,0,0,0,1,1,1,1,1,0,0, ...]
    - First sentence => 0
    - Second setence => 1

### 7. Programatically Understanding Tokenizations
```py
import transformers
from transformers import DistilBertTokenizer
tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
input = tokenizer.encode_plus(
  " I love chess", "I love soccer", 
  add_special_tokens= True,
  max_length = 20, padding='max_length',
  truncation = True, return_token_type_ids = True,
  return_attention_mask = True
)
print(f"Input Ids: {input['input_ids']}")
print("Attention mask:", input['attention_mask'])
print("Token type ids:", input['token_type_ids'])
'''
Input Ids: [101, 1045, 2293, 7433, 102, 1045, 2293, 4715, 102, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
Attention mask: [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
Token type ids: [0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
'''
```

### 8. BERT vs. DistilBERT
- BERT: 12 layers of transformers, 110M parameters
  - Standard transformers
- DistilBERT: 6 layers of transformers, 66M parameters
  - Distlled version of transformers
  - 6x faster in inference

### 9. Embeddings in a Continuous Vector Space
- Tokenization -> Embedding layer -> transformer layers ...
- Embedding: converting string into numerics
  - Maps tokens into vector dimensions
  - BERT base: 768 dimenions (=3x256)
  - ChatGPT: 1536-3072
  - Llama3: 384, 1024, 2048

## Section 3: Positional Encodings

### 10. Introduction to Positional Encodings
- Inputs -> input embedding + positional encoding -> transformer layers
- Positional encoding: relative or absolute positions of words 
- RNN based encoder vs transformer encoder
  - RNN gets words in sequence
    - "I" -> RNN
    - "love" -> RNN
    - "dogs" -> RNN
    - Has information of order/sequence
  - Transformer gets words in parallel
    - "love", "I", "dogs" -> Transformers
    - No info of order/sequence
    - We need extra info of order/sequence from positional encoding

### 11. How Positional Encodings Work
- Regarding "I am a robot"
- Item token embeddings: [EI],[Eam], [Ea], [Erobot]
  - Ei = [1.0, 0.5, 0.3, 0.0]
  - Eam = [0.9, 0.8, 0.2, 1.0]
  - Ea = [0.7, 0.1, 0.4, 0.0]
  - Erobot = [1.1, 0.4, 0.3, 1.0]
- Item Positional encoddings: [P0], [P1], [P2],[P3]
- Item combined embeddings: [[EI+P0], [Eam+P1], [Ea+P2], [Erobot+P3]]

### 12. Understanding Even and Odd Indicies with Positional Encodings
 - d=4 for simplicity : dimension of positional encoding. Must be same to the embedding size. 768 in BERT
 - n = 100: a user-defined hyperparameter for the range of wavelength
- For even indices: PE(pos,2i) = sin(pos/100^(2i/d))
- For odd indices, PE(pos,2i+1) = cos(pos/100^(2i/d))
![pos_enc_matrix](./pos_enc_ch09.png)
- ["I", "am", "a", "robot"] yields positional encoding matrix with d=4 and n=100 as:
```
0     1    0    1
0.84  0.54 0.1  1.0
0.91 -0.42 0.20 0.98
0.14 -0.99 0.30 0.96
```

### 13. Why we Use Sine and Cosine Functions for Positional Encodings
- Smooth and continuous
- Repeating patterns
- Dimension of positional encoding must match with embedding 

### 14. Understanding the Nature of Sine and Cosine Functions
- Why so many dimensions?
  - Uniqueness: Any two words will not have the same encoding
  - Expressiveness: More dimensions enable the model to capture subtle nuances of word order
  - Robustness: high dimensional encodings are less prone to interference or confusion
- The multidimensional nature of positional encodings is like a fingerprint for each word's position within a sentence
- The repetitive pattern of sin/cos can capture the short-range and long-range dependencies

### 15. Visualizing Positional Encodings in Sine and Cosine Graphs
![pos_plot](pos_plot_ch12.png)

### 16. Solving the Equations to get the Positional Encodings
- For "I"
  - pos = 0
  - Dimension=0 (i=0), 
    - PE0,0 = sin(0/100^(2*0/4)) = 0
    - PE0,1 = cos(0/100^(2*0/4)) = 1
  - Dimension=1 (i=1),
    - PE0,2 = sin(0/100^(2*1/4)) = 0
    - PE0,3 = cos(0/100^(2*1/4)) = 1
- For "am"
  - pos = 1
  - i=0:
    - PE1,0 = sin(1/100^(2*0/4)) = sin(1) $\approx$ 0.8415
    - PE1,1 = cos(1/100^(2*0/4)) = cos(1) $\approx$ 0.5403
  - i=1:
    - PE1,2 = sin(1/100^(2*1/4)) = sin(0.1) $\approx$ 0.0998
    - PE1,3 = cos(1/100^(2*1/4)) = cos(0.1) $\approx$ 0.9950
- Now combine embeddings with positional encoding:
  - C1 = E1 + PE1 = [1+0, 0.5+1, 0.3+0, 0.0 +1.0] = [1.0, 1.5, 0.3, 1.0]
  - C2 = E2 + PE2 = [1.74,  1.34, 0.3, 2.0]
  - C3 = E3 + PE3 = [1.61, -0.32, 0.6, 0.98]
  - C4 = E4 + PE4 = [1.24, -0.59, 0.6, 1.96]

## Section 4: Attention Mechanism and Transformer Architecture

### 17. Introduction to Attention Mechanisms

### 18. Query, Key, and Value Matrix
- Tokenization -> embedding vectors + positional encodings 
  - Now multiply every word vector with 3 matrices
  - Produces 3 vectors of query, key, value
  - Attention score matrix = matmul(query vector, key vector)
  - self attention = matmul(normalized score matrix, value vector)

### 19. Getting started with our Step by Step Attention Calculation
- A given sentence: "The bank of the river was flooded!"
- Item tokens: [CLS], The, bank, of, the, river, was, flooded, [SEP]
- Assume 3 dim (DistilBert has 768)
- Creating Embedding vectors:
  - [CLS] = [1.0, 0.2, 0.1]
  - The = [0.2, 0.8, 0.1]
  - bank = [0.2, 0.1, 0.9]
  - of = [0.9, 1.0, 0.2]
  - the = [0.2, 0.8, 0.1]
  - river = [0.0, 0.9, 0.9]
  - was = [0.3, 0.8, 0.9]
  - flooded = [0.1, 0.9, 0.8]
  - [SEP] = [0.0, 0.3, 0.1]
- W_Q, Q_K, W_V: Query, Key, Value matrices
  - They are consistent across all inputs and represent weight matrices that are learned during backpropagation
  - In BERT, DistilBERT, they are of size 768x64
  - Assume 3x3 here for the simplicity
  - W_Q = [0   0   0  ;  0   15.33 0   ; 0   0  -13.11]  
  - W_K = [0.1 0.2 0.3 ; 0.4 0.5   0.6 ; 0.7 0.8  0.9]
  - W_V = [0.7 0.8 0.9 ; 1.0 1.1   1.2 ; 1.3 1.4  1.5]

### 20. Calculating Key Vectors
- Key matrix W_K
  - Learns weights during training that transform token embeddings to key vectors
  - The purpose is to enrich the embeddings
  - The transformation x*W_k provides capturing the contextual relationship b/w tokens
- K_[CLS] = [0.25 0.38 0.51]
- K_The = [ 0.41 0.52 0.63]
- K_flooded = [0.93 1.11 1.29]
- Combine all results into a single matrix: 9x3 matrix

### 21. Query Matrix Introduction
- The similarity b/w the query and key vectors determine attention score, indicating how much focus should be given to various parts of the input sequence
- Query matrix learns weights, helping each token find and focus on the most important relationships with other words
- Summary
  - Embedding finds the dimensional orientations
  - Key matrix enriches embedding, labeling its content (what it offers)
  - Query matrix finds the relationship (what it looks for) among tokens
    - When a word has many meanings, this can find the practical meaning in the sentence
  - Attention score = (what it looks for) $\cdot$ (what it offers)

### 22. Calculating Raw Attention Scores
- For "river"
  - embedding vector = [0.0, 0.9, 0.9]
  - K vector = [0.99 1.17   1.35]
  - Q vector = [0    13.8 -11.8]
- Raw score = K $\cdot$ Q
  - For "river"
    - CLS: -0.774
    - The: -0.258
    - Bank: 0.204
    - Of: -0.798
    - River: 0.216
      - Very high as it points the self
    - Was: 0
    - Flooded: 0.096

### 23. Understanding the Mathematics behind Dot products and Vector Alignment
- Why dot product works?
  - Because the dot product measures how much those two vectors are similar

### 24. Visualising Raw Attention Scores in 2 Dimensions

### 25. Note on Normalization Before Softmax
- Attention scores are normalized before softmax to prevent any sharp probability distribution and promote stable training

### 26. Converting Raw Attention Scores to Probability Distributions with Softmax
- Raw attention scores
- Normalization
- Softmax activation: softmax ($s_i$) = $e^{s_i}/\sum_j e^{s_j}$
- For "river", [0.0576 0.0964 0.1530 0.0562 0.0964 0.1549 0.1248 0.1374 0.1233]

### 27. Understanding the Value Matrix and Value Vector
- Value vectors contain the detailed information of each token
  - Used to produce the final output of the attention mechanism
  - Essentially, these are the transformed embeddings that are weighted and summed based on the attention scores derived from query-key similarity
  - Value vector: "potential meanings" of a word
  - Attention scores: determine which of these meanings are most relevant in a given context

### 28. Calculating the Final Context Aware Rich Representation for the word "river"
- x*W_V
  - For [CLS]:   [1.03 1.16 1.29]
  - For The:     [1.07 1.18 1.29]
  - For Bank:    [1.41 1.53 1.65]
  - For River:   [2.07 2.25 2.43]
  - For Flooded: [2.01 2.19 2.37]
- Apply softmax weights to value vectors
  - Weighted [CLS]: [0.0593 0.0668 0.0743]
  - Weighted Bank:  [0.2158 0.2340 0.2525]
  - Weighted River: [0.3205 0.3486 0.3766]
- The final context-aware representation for "river" is calculated by summing all the weighted vectors for each token in the input sequence: [1.5094 1.6410 1.7726]

### 29. Understanding the Output
- The result reflects the aggregated influences from all tokens weighted by their significance to the context of "river" as computed by the attention mechanism

### 30. Understanding Multi Head Attention
- In DistilBert, each transformer layer has 12 attention heads
  - 6 layers total then 6x12=72 attention heads total
  - There are 12 different query/key/value vectors in each layer
  - 12 different query/key/value matrices per layer
- Each attention head computes a separate attention mechanism independently - its own Q/K/V matrices
- The examples above have a single head only
- Focus areas for groups of attention heads
  - Heads 1-12 (layer1): basic syntax and grammar
  - Heads 13-24 (layer2): lexical relationships
  - Heasd 25-36 (layer3): Contextual understanding
  - Heads 37-48 (layer4): semantic roles and dependencies
  - Heads 49-60 (layer5): discourse and narrative flow
  - Heads 61-72 (layer6): specialized analysis and integration

### 31. Multi Head Attention Example, and Subsequent layers
- In each layer, 12 different results are concatenated (not summed)
  - For "river", 3x12 = 36 elements vector
- After concatenation:
  - Transformation: the concatenated vector for each token then passes through a feed-forward neural network within the same transformer layer. This network consists of two linear transformations with a ReLU activation in b/w
  - Residual connection: the output of the feed-forward network is added back to the input of the layer via a residual connection. This is for the vanishing gradient problem
  - Layer normalization: zero mean and unit variance

### 32. Masked Language Modeling
- Randomly masks some of the input words
- Such training enables auto completion (?)

## Section 5: Mathematics Behind Vision Transformers

### 33. Vision Transformers vs Convolutional Neural Networks
- Vision Transformers (ViTs) process images as sequences of patches and use self-attention to model global relationship. Convolutional Neural Networks (CNNs) use convolutional filters to detect local spatial patterns such as edges and textures
- When to use each
  - CNN:
    - Dataset is small or domain-specific (medical imaging or defect detection)
    - Fast/efficient inference (mobile or embedded systems)
    - Local texture and spatial detail matter most
  - ViTs
    - Large-scale data or pretrained models available
    - Global context and relationships are important - e.g., scene understanding, segmentation, multimodal vision-language tasks
    - You need interpretability and transfer learning from huge datasets

### 34. Quadratic Operations
- In transformers, attention measures how strongly each token relates to every other token. It is computed through pairwise multiplications b/w token representations - meaning that every token looks at all others
- This makes attention a quadratic operation with respect to the number of tokens n:
  - Complexity = $n \times n$ = $n^2$
  - A text paragraph of 500 tokens = $500^2$ = 250,000 attention calculatoins
  - A simple $256\times 256$ image has 65,536 pixels => $65,536^2 \sim 43 \rm billion$ calculations
  - Classical transformers don't scale well for images
- Encoder vs decoder attention
  - For "Cats eat mice"
  - Enconder Self-Attention (looks every where)
    - cats -> cats, cats -> eat, cats -> mice
    - eat -> cats, eat -> eat, eat-> mice
    - mice -> cats, mice -> eat, mice-> mice
  - Decoder (causal attention - can't look ahead)
    - cats -> cats
    - eat -> cats, eat -> eat
    - mice -> cats, mice -> eat, mice -> mice
- A decoder-only model (like GPT) cannot look-ahead. Now the number of operations rreduces but still grows quadratically
- Decoder ops = $ \frac{n^2 + n}{2}$
- Encoder ops = $n^2$
  - Ex: for 4 tokens, encode takes 16 ops while decoder takes 10 ops

### 35. Introduction to Vision Transformers and Joint Training with Embeddings
- Map each flattend patch to an embedding with a small linear layer: $e_p = x_p W_E + b_E$
  - $x_p$ is the flattened pixel vector of patch $p$
  - $W_E$ is the learned patch embedding weight matrix
  - $b_E$ is a learned bias
  - $e_p$ is the patch embedding

<figure>
<img src="./vit_arch.png" height="400">
<figcaption> Understanding the ViT architecture: The left part shows how an image is divided into fixed-size patches (e.g., 16x16). Each patch is flattend and linearly projected to a patch embedding. These embeddings, plus a learned [CLS] token and positional encodings, form th einput sequence to the Transformer Encoder (right). Across stacked layers with Multi-Head Attention and feed-forward blocks, the [CLS] token aggregates information from all patches via attention. After the final layer, this aggregated [CLS] representation is passed to a small MLP head to produce class probabilities (e.g., 'car', 'rail', 'bird'). </figcaption>
</figure>

- Why not lookup table in MLP?
  - Images don't have unique tokens - all image patches are different

- Positional embeddings: each embedding $e_p$ is combined with a position vector $p_p$ that encodes its spatial location
  - $z^{(0)} = [e_{[CLS]}; e_1 + p_1; e_2+p_2; ...]$
  - $p_p$ vectors are learned absolute positional embeddings
- Jointly-learned embeddings: in classical NLP pipelines, token embeddings are commonly pre-trained or at least initialized from a language model. In ViT, the patch-embedding layer $W_E$ is typically learned together with the entire network from scratch on the vision task

### 36. Understanding Attention Mechanisms, Brief Summary
- End-to-end example
  - Input patches (conceptual): [CLS], patch_sky, patch_grass, patch_dog_face, patch_dog_body
  - Layer 1 (early focus)
    - [CLS] notices a high similarity (via dot product) b/w patch_dog_face and patch_dog_body
    - It updates its representation to emphasize "dog-related" evidence and downweight unrelated regions (e.g., a distant tree)
  - Layer 6 (mid-level concepts)
    - The model aggregates mid-level cues: "fur texture", "face structure", "sunlight highlights"
    - [CLS] nwo represents "furry face + body under bright sun", integrating multiple patches coherently
  - Layer 12 (final understanding)
    - The representation is clear enough for the head to decide : "dog in the sun"
    - Attention at this stage is sharper and more semantically targeted: irrelevant patches contribute less
- Similarity == Dot product
  - $s_{ij} = \frac{q_i\cdot k_j}{ \sqrt{d}}$

### 37. Understanding the Full Vision Transformer Pipeline

<img src="./step1_vit.png" height="250">

<img src="./step2_vit.png" height="400">

<img src="./step3_vit.png" height="500">

<img src="./step4_vit.png" height="300">

<img src="./final_vit.png" height="400">

- CLS as the aggregator (depth matters): [CLS] is the final aggregator passed to the MLP head. However, with one attetion layer you mainly see direct mixing (e.g., CLS with P1 and P2). After many layers (e.g., 12 in a classic ViT), P1 and P2 have already mixed with each other multiple times, so their vectors carry shared context. When [CLS] attends in deeper layers, it aggregates tokens that already include one another, so the [CLS] vector captures rich, global relationships across the whole image. Every Transformer layer has its own set of learnable parameters for the query, key, and value projectsion. So if you have 12 layers, you actually have 12 different sets of Query, Key, Value matrices. The output vector from one layer becomes the input to the next layer
- How many layers and what changes across them?
  - ViT variants commonly use 12, 24, or more layers
  - Early layers: focus on local textures and edges
  - Middle layers: integrate parts (e.g., face + body)
  - Late layers: consolidate global semantics (e.g., "dog in the sun")
- Classification head
  - A common simple head is a single linear map from the final [CLS] vector to class logits, e.g., $768\times$ num_classes
  - Reminder: the [CLS] token is the final aggregator of patch information and is what gets passed into this MLP head
  - For large datasets (e.g., Image-Net-1k), a common shape is $768\times 1000$ (single linear layer to 1000 classes). Wtih a softmax at the ned
- Note on Segment Anything (SAM)
  - In addition to classic ViT, SAM adds additional heads and logic for mask prediction
- Takeaways
  - ViT learns patch representations end-to-end from pixels to labels
  - The [CLS] token "tends to all patches", gathering global meaning through attention
  - Dot-product similarity guides which patches influence each other
  - With depth, attention shifts from textures to parts to objects, enabling robust classification

## Section 6: Mathematics Behind Meta's SAM (Segment Anything Model)

### 38. Introduction to Prompt Encoders for SAM
- SAM components
  - Image encoder (ViT): patchefies the image and produces image tokens Y (embeddings)
  - Prompt encoder: turns clicks/boxes/masks (or auto prompts) into sparse prompt tokens
  - Mask decoder
    - Prompt self-attention
    - prompt -> image and image -> prompt attention
    - Final heads: mask tokens -> mask logits

### 39. SAM AutoPrompt Mode
- SAM mask decoder: three attention sublayers (starting with prompt self-attention)
  - Prompt embeddings (object-finder queries)
  - Auto-prompt note

<img src="./part39_1.png" height="400">

<img src="./part39_2.png" height="300">

  - Updated prompt embeddings after self-attention (and residual): The output O from prompt self-attention (followed by a residual/skip connection $Y_s = S+ O$) represents the updated prompt embeddings after self-attention
  - Cross-attention (prompts query the whole image): now these updated prompt embeddings $Y_s$ query every patch (the whole image) via prompt-> image cross-attention against the ViT image otkens $Y$
- Self-attention vs cross-attention
  - Self-attention: patch-to-patch context
    - Sources: Q,K,V from the same sequence
    - Builds global context 
  - Cross-attention: source-to-target alignment
    - Sources: Q from one sequence or set of queries. K and V are from different source like visual patch features
    - Grounds non-image or query tokens in visual features

### 40. SAM Manual Click Mode

<img src="./part40_1.png" height="500">

<img src="./part40_2.png" height="200">

- Effect of the manual click: a manual click is present in $S$, both the auto-prompts and the manual click now carry information about where to look and what to prioritize

### 41. Vision Transformer Embeddings Inside SAM

<img src="./part41_1.png" height="400">

<img src="./part41_2.png" height="450">

<img src="./part41_3.png" height="150">

### 42. Calculating Attention Score for Vision Transformers in SAM

<img src="./part42_1.png" height="500">

<img src="./part42_2.png" height="400">

-  $A$ contains attention weights (probabilities) showing how much each patch attends to the others. The middle column of $A$ is almost 1 for every row, indicating that each query places (virtually) all its mass on the second key - each patch has learned that patch 2 dominates 

- $O=AV$: multiplying attention weights ($A$) by value vectors $V$ to produce context-aware representations: $O=AV$ allows each patch to gain a whole image view:

<img src="./part42_3.png" height="200">

- Each row in $O$ represents what a patch "sees" - a summary of information gathered from all other patches - since every row of $A$ places all mass on column2, each patch's context is dominated by patch 2

<img src="./part42_4.png" height="150">

### 43. How SAM is Trained
- SAM has a ViT image encoder that turns the picture into embeddings (image tokens) and a prompt encoder that turns clicks oir auto-prompts into prompt tokens. In the decoder, the prompt tokens first do prompt self-attention to share context, then use two-way attention - prompt->image (queries over image keys/values) and image->prompt - to exchange information and lock onto regions. Finally, the decoder outputs a few low-resolution mask candidates plus an IoU score and upsamples the best one; with no clicks, auto-prompt simply samples many points and runs the same steps automatically
- Two modes
  - Manual (interactive): user supplies positive/negative points, a box, or a mask
  - Auto-prompt: SAM automatically samples a dense set of point prompts, decodes masks for each, then filters and de-duplicates them
- How training shapes "Object Finders"
  - SAM is trained at scale on the SA-1B corpus (11M images and 1B ground-truth masks)
  - During training:
    - Prompt tokens act as queries that attend over ViT image keys. The attention score is a dot product: larger values indicate stronger alignment with a region
    - Because supervision spans billions of ground-truth masks, these learned queries progressively specialize into "object finders". Backpropagation encourages high scores where true objects lie, shaping each query's preference
    - At inference (auto-prompt), the image is encoded to $Y$. A fixed, learned bank of object finder queries attends over $Y$. Locations with large $QK^T$ indicate strong alignment and are prioritized in subsequent decoding steps

### 44. Calculating Prompt Self Attention for SAM

<img src="./part44.png" height="400">

### 45. Prompt Image Cross Attention

<img src="./part45_1.png" height="400">

<img src="./part45_2.png" height="200">

<img src="./part45_3.png" height="400">

### 46. Image to Prompt Cross Attention
- Two way attention, reverse direction

<img src="./part46.png" height="500">

### 47. Finishing SAM Example Part 1

<img src="./part47_1.png" height="300">

<img src="./part47_2.png" height="400">

<img src="./part47_3.png" height="300">

<img src="./part47_4.png" height="600">

### 48. Finishing SAM Example Part 2

<img src="./part48_1.png" height="300">

<img src="./part48_2.png" height="500">

<img src="./part48_3.png" height="40">

### 49. Finishing

## Section 7: (Optional) Math Behind Backpropagation - The algorithm behind all Machine Learning

### 50. Introduction to Our Simple Neural Network
- Setup & notation
  - input: x=2, True label: y=20, Initial weights: w1=2, w2=0.5, Learning rate: $\alpha$ = 0.01

<img src="./part50.png" height="100">

### 51. Why We Use Computational Graphs
- Back propagation is very fast

### 52. Conducting the Forward Pass
- Mean Squared Error (MSE): $L = \frac{1}{2} (y-\hat y)^2$
- Forward pass (before update)
  - Hidden node output: h=x*w1 = 2x2 = 4
  - Predicted output: $\hat y$ = 2x2x0.5
  - Calculated initial loss: $L$ = $\frac{1}{2} (20-2)^2$ = 162

### 53. Roadmap to Understanding Backpropagation

### 54. Derivatives Theory
- A slope at a point of a curve

### 55. Numerical Example of Derivatives

### 56. Understanding Partial Derivatives

### 57. Understanding Gradients

### 58. Understanding What Partial Derivatives Do (Example)

### 59. Introduction to Backpropagation

### 60. Understanding the Chain Rule (Optional)

### 61. Gradient Derivation of the Mean Squared Error Loss Function
- The derivative of the Loss function: 
  - $\frac{\partial L}{\partial \hat y} = \frac{\partial}{\partial \hat y} \big( \frac{1}{2} (y-\hat y)^2\big) = (y-\hat y)\cdot  \frac{\partial}{\partial \hat y} (y-\hat y) = -(y-\hat y) = \hat y - y$

### 62. Visualizing the Loss Function + Gradients

### 63. Using the Chain rule to Calculate the Gradient of w2
- $\frac{\partial \hat y}{\partial w_2} = h$

### 64. Using the Chain Rule to Calculate the Gradient of w1

### 65. Visualizing Gradient Descent

### 66. Introduction to Gradient Descent
- The gradient ($\frac{\partial L}{\partial w_2}$) points in the direction of the steepest increase of the loss $L$
  - If we want to minimize the loss, we need to move in the opposite direction of the gradient
  - We update $w$ as: $w =  w- \alpha \frac{\partial L}{\partial w}$

### 67. Understanding the Learning Rate (Alpha)
- When alpha is:
  - Too low: requires many updates before reaching the minimum point
  - Just right: the optimal learning rate swiftly reaches the minimum point
  - Too high: causes drastic updates which lead to divergent behaviors

### 68. Moving in the Opposite Direction of the Gradient

### 69. Calculating Gradient Descent by Hand

### 70. Coding our Simple Neural Network Part 1
```py
import numpy as np
# Forward pass
def forward_pass(x,w1,w2):
  h = x*w1
  yhat = h * w2
  return h, yhat
# Loss function  
def mse_loss(y,yhat):
  return 0.5*(y-yhat)**2
```

### 71. Coding our Simple Neural Network Part 2
```py
# gradient (backdrop)
def compute_gradients(x,w1,w2,y):
  h,yhat = forward_pass(x,w1,w2)
  dL_dy_hat = (yhat-y)
  dL_dw2 = dL_dy_hat * h
  dL_dw1 = dL_dy_hat * (x * w2)
  return dL_dw1, dL_dw2
```

### 72. Coding our Simple Neural Network Part 3
```py
# training loop
def train_network(x,y,w1_init, w2_init, alpha=0.01, epochs=10):
  w1,w2 = w1_init, w2_init
  for i in range(epochs):
    h,yhat = forward_pass(x,w1,w2)
    loss_val = mse_loss(y,yhat)
    dL_dw1, dL_dw2 = compute_gradients(x,w1,w2,y)
    print(f"Iteration {i+1:2d}:"
          f"w1={w1:7.3f}, w2={w2:7.3f},"
          f"yhat={yhat:7.3f}, Loss={loss_val:8.3f}")
    w1 -= alpha*dL_dw1
    w2 -= alpha*dL_dw2
  return w1,w2
```

### 73. Coding our Simple Neural Network Part 4
```py
if __name__== "__main__":
  x=2.0
  y=20.0
  w1_init = 2.0
  w2_init = 0.5
  alpha = 0.01
  w1_final,w2_final = train_network(
    x,y, w1_init, w2_init, alpha=alpha, epochs=10
  )
  print ("Training complete")
```

### 74. Coding our Simple Neural Network Part 5
```bash
Iteration  1:w1=  2.000, w2=  0.500,yhat=  2.000, Loss= 162.000
Iteration  2:w1=  2.180, w2=  1.220,yhat=  5.319, Loss= 107.763
Iteration  3:w1=  2.538, w2=  1.860,yhat=  9.443, Loss=  55.730
Iteration  4:w1=  2.931, w2=  2.396,yhat= 14.045, Loss=  17.729
Iteration  5:w1=  3.216, w2=  2.745,yhat= 17.658, Loss=   2.742
Iteration  6:w1=  3.345, w2=  2.896,yhat= 19.372, Loss=   0.197
Iteration  7:w1=  3.381, w2=  2.938,yhat= 19.867, Loss=   0.009
Iteration  8:w1=  3.389, w2=  2.947,yhat= 19.974, Loss=   0.000
Iteration  9:w1=  3.391, w2=  2.949,yhat= 19.995, Loss=   0.000
Iteration 10:w1=  3.391, w2=  2.949,yhat= 19.999, Loss=   0.000
Training complete
```

### 75. Introduction to Our Advanced Neural Network
<img src="./part75.png" height="200">

- x1 = 1, x2 = 2
- w1 = 0.10, w2 = -0.30, w3 = 0.50
- Sigmoid activation function: $\sigma(z) = \frac{1}{1+e^{-z}}$
- y = 1

### 76. Conducting the Forward Pass

### 77. Getting Started with Backpropagation

### 78. Getting the Derivative of the Sigmoid Activation Function (Optional)
- $\frac{\partial \sigma(u)}{\partial u} = \sigma(u) [ 1 - \sigma(u)]$

### 79. Implementing Backpropagation with the Chain Rule

### 80. Understanding How w3 Affects the Final Loss

### 81. Calculating Gradients For Z1

### 82. Understanding How w1 & w2 Affect the Loss
- $\frac{\partial Loss}{\partial w_1} = \frac{\partial Loss}{\partial z_1} \cdot \frac{\partial z_1}{\partial w_1}$

### 83. Implementing Gradient Descent By Hand

### 84. Coding our Advanced Neural Network Part (Implementing Forward Pass + Loss)
```py
import math
def sigmoid(z):
  return 1./(1.0 + math.exp(-z))
def sigmoid_derivative(sigmoid_output):
  return sigmoid_output * (1.0 - sigmoid_output)
x1, x2 = 1.0, 2.0  
t = 1.0
w1 = 0.10
w2 = -0.30
w3 = 0.50
eta = 0.1
num_epochs = 10
for epoch in range(num_epochs):
  z1 = w1 * x1 + w2 * x2
  h1 = sigmoid(z1)
  z2 = w3 * h1
  y_hat = sigmoid(z2)
  # MSE Loss calculation
  error = 0.5 * (t - y_hat) ** 2
  # Backward pass (using the chain rule)
  dL_dy = y_hat - t
  dy_dz2 = sigmoid_derivative(y_hat)
  dL_dz2 = dL_dy * dy_dz2
  dL_dw3 = dL_dz2 * h1
  dh1_dz1 = sigmoid_derivative(h1)
  dL_dz1 = dL_dz2 * w3 * dh1_dz1
  dL_dw1 = dL_dz1 * x1
  dL_dw2 = dL_dz1 * x2
  # Gradient descent
  w1 -= eta * dL_dw1
  w2 -= eta * dL_dw2
  w3 -= eta * dL_dw3
  print(f"Epoch {epoch + 1}: "
        f"y_hat = {y_hat:.5f} "
        f"Error = {error:.5f} "
        f"Updated weights: w1= {w2:.5f}, w1= {w2:.5f}, w3= {w3:.5f}")
print(f"Training has completed")  
```

### 85. Coding our Advanced Neural Network Part 2 (Implement Backpropagation)

### 86. Coding our Advanced Neural Network Part 3 (Implement Gradient Descent)

### 87. Coding our Advanced Neural Network Part 4 (Training our Neural Network)
```bash
Epoch 1: y_hat = 0.54705 Error = 0.10258 Updated weights: w1= -0.29736, w1= -0.29736, w3= 0.50424
Epoch 2: y_hat = 0.54764 Error = 0.10231 Updated weights: w1= -0.29470, w1= -0.29470, w3= 0.50849
Epoch 3: y_hat = 0.54824 Error = 0.10204 Updated weights: w1= -0.29202, w1= -0.29202, w3= 0.51274
Epoch 4: y_hat = 0.54884 Error = 0.10177 Updated weights: w1= -0.28931, w1= -0.28931, w3= 0.51701
Epoch 5: y_hat = 0.54945 Error = 0.10150 Updated weights: w1= -0.28659, w1= -0.28659, w3= 0.52130
Epoch 6: y_hat = 0.55007 Error = 0.10122 Updated weights: w1= -0.28384, w1= -0.28384, w3= 0.52559
Epoch 7: y_hat = 0.55069 Error = 0.10094 Updated weights: w1= -0.28106, w1= -0.28106, w3= 0.52989
Epoch 8: y_hat = 0.55131 Error = 0.10066 Updated weights: w1= -0.27827, w1= -0.27827, w3= 0.53421
Epoch 9: y_hat = 0.55195 Error = 0.10037 Updated weights: w1= -0.27545, w1= -0.27545, w3= 0.53853
Epoch 10: y_hat = 0.55259 Error = 0.10009 Updated weights: w1= -0.27261, w1= -0.27261, w3= 0.54287
Training has completed
```


