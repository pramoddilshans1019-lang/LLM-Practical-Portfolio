# Final Reflection

## What I built
Across the practical sessions I moved from a classical machine learning pipeline to building a Transformer from scratch, adapting a real pre-trained LLM, grounding an LLM in documents with RAG, and finally giving it tools and memory as an agent. Taken together, the labs follow the same path as the history of NLP: from counting words, to learning context with attention, to adapting large pre-trained models efficiently, and then to connecting them to external knowledge.

## Key lessons

**1. Representation matters more than the classifier.**
In Lab 01, Logistic Regression and Linear SVM performed almost the same (F1 0.80 and 0.81), while switching from raw counts to TF-IDF gave the biggest improvement (F1 0.823). The clearest failure, "Not bad, actually quite enjoyable" classified as negative, showed the core weakness of Bag-of-Words: it has no idea of word order or context. That limitation is exactly what attention-based models were designed to solve.

**2. Attention, residual connections and normalisation make Transformers trainable.**
Implementing every component of a GPT-style model in Lab 03 made the architecture concrete: causal masking, scaled dot-product attention, multiple heads, residual connections and layer normalisation each have a clear job. My tiny character-level model reached a perplexity of 3.61, down from 97 for random guessing, and learned story structure and spelling. It still produced grammatical errors and invented words, which showed me how much scale (parameters, data, compute and better tokenisation) real LLMs need for coherent text.

**3. Tokenisation is not neutral.**
Comparing tokenisers showed that Sinhala and Tamil need many more tokens than English for the same sentence. For Sri Lankan languages this means higher cost, slower generation and less usable context, which is an important practical and fairness issue for local LLM applications.

**4. Fine-tuning changes behaviour more than knowledge.**
In Lab 04, QLoRA let me fine-tune a 0.5B model on a free T4 GPU by training only 1.75% of its parameters, in about 90 seconds. The fine-tuned model learned the shop's facts and tone for questions it had seen, and generalised to a reworded question about the WhatsApp number. But for questions outside the 35 examples, it confidently invented facts, such as stocking "iPhone models from 5th April 2019 onwards". Fine-tuning made its hallucinations sound *more* believable. This is why, for facts that change or must be accurate, retrieval-augmented generation is the safer design, which is also the main recommendation of my C1 report.

**5. RAG makes knowledge updatable and verifiable, but has its own failure modes.**
In Lab 05 I built a local University AI Assistant with LangChain, ChromaDB, Ollama and Streamlit, and extended it so users can upload their own PDFs. A newly uploaded PDF was usable within a second, with no retraining, and every answer showed its source file and page. The assistant never hallucinated and correctly refused an out-of-scope question. Its failures were *false refusals*: the right chunk was retrieved, but the small 3B model refused because the question used words ("C1 report", "lab 4") that did not appear in the text. Inspecting the retrieved sources taught me to separate retrieval failures from generation failures, and confirmed the conclusion from Lab 04 from the other side: RAG fixes the knowledge problem that fine-tuning cannot, but answer quality still depends on the LLM and on how the question is phrased.

**6. Agents are only as reliable as their weakest step.**
In Lab 06 my agent chose the correct tool in every test, from opening Windows Calculator to searching files and recalling my name from SQLite after a restart. But the failures were revealing: the small model sent malformed tool arguments and then claimed the action had succeeded; memory extraction saved meaningless "facts"; and when the agent wrote its own search query, RAG retrieved the wrong chunks and the model invented an answer that the fixed Lab 05 pipeline had got right. Giving an LLM more autonomy multiplies the places where it can go wrong, so agents need honest error reporting, safe tool design (no overwriting files, no typing into existing documents) and enforced grounding.

**7. Engineering problems are part of the work.**
I ran into practical issues that are common in real LLM work: no free GPU available, so Lab 03 had to train on CPU with reduced settings; a CSV parsing problem in Lab 01; a PowerShell execution-policy block in Lab 05; tool-argument, Notepad and memory-extraction bugs in Lab 06; and a mixed-precision error in Lab 04 (`not implemented for 'BFloat16'`) caused by a newer TRL version on a T4 GPU, which I fixed by training the LoRA adapters in fp32. Debugging these taught me to read tracebacks carefully and understand data types and hardware limits.

## Skills gained
- Text preprocessing, feature engineering and classical model evaluation (accuracy, precision, recall, F1, confusion matrix)
- Implementing and training a Transformer in PyTorch, and evaluating language models with cross-entropy and perplexity
- Parameter-efficient fine-tuning with LoRA / QLoRA using Hugging Face `transformers`, `peft` and `trl`
- Designing fair evaluations that compare models on the same seen and unseen inputs
- Building a local RAG application with LangChain, ChromaDB, Ollama and Streamlit, including multi-document upload
- Building tool-using agents with short-term, long-term (SQLite) and working memory
- Working with GPU and CPU constraints in cloud notebooks, and building simple Gradio and Streamlit interfaces

## Looking ahead
The next step would be to combine what these labs showed: use a pre-trained model for language ability, retrieval for facts (as in Lab 05, with hybrid search or query rewriting to reduce false refusals), and light fine-tuning only for style and format, then evaluate it carefully in each language its users speak.
