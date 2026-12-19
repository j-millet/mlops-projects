# RAG vs tools comparison

## Setup

- 190 documents: wikipedia pages and song lyrics of Taco Hemingway
- ChromaDB for rag retrieval
- Regex search and file read tools for agent
- LLM: google's `gemini-3.5-flash-lite`

## Results

| #   | question type | question content                                               | nothing                                            | rag                               | tools                                                                    |
| --- | ------------- | -------------------------------------------------------------- | -------------------------------------------------- | --------------------------------- | ------------------------------------------------------------------------ |
| 1   | simple        | kim jest foodvillain?                                          | incorrect, 1.63s, 24/310 tokens                    | correct, 1.42s, 4035/240 tokens   | correct, 2.37s, 27315/234 tokens                                         |
| 2   | exact info    | kiedy rozwiedli sie rodzice taco?                              | incorrect, 1.00s, 28/147 tokens                    | correct, 0.66s, 5102/37 tokens    | correct, 5.54s, 68602/361 tokens                                         |
| 3   | multi hop     | kim jest artysta z którym taco nagrał dwa duże albumy?         | correct, 1.41s, 33/226 tokens                      | correct, 0.83s, 5204/69 tokens    | correct, 2.01s, 18109/136 tokens                                         |
| 4   | multi hop     | kim jest piotr - łotr?                                         | incorrect, 3.66s, 27/880 tokens                    | incorrect, 1.06s, 2940/136 tokens | correct, 4.36s, 15240/621 tokens                                         |
| 5   | aggregation   | w ilu piosenkach taco występuje ruda?                          | incorrect, 1.64s, 31/327 tokens                    | incorrect, 1.02s, 5170/135 tokens | partially correct, 10.21s, 98516/1304 tokens                             |
| 6   | aggregation   | podaj wszystkie piosenki gdzie taco wspomina o raperze drake   | incorrect, 3.03s, 34/686 tokens                    | incorrect, 0.94s, 2949/112 tokens | correct (one other mention was by feat artist), 7.82s, 235619/391 tokens |
| 7   | incorrect     | w którym albumie taco śpiewa o pięknie budapesztu?             | incorrect, 0.90s, 34/108 tokens                    | correct, 1.11s, 4640/51 tokens    | incorrect, 7.96s, 8300/216 tokens                                        |
| 8   | simple        | kim jest pasażer w albumie "Marmur"?                           | incorrect, but looks correct, 2.60s, 31/498 tokens | correct, 1.24s, 5937/172 tokens   | partially correct, 3.51s, 7160/467 tokens                                |
| 9   | multi hop     | do czego nawiązuje "jakby rozmawiała z robotem" w "ostatni?"?  | incorrect, 2.21s, 40/368 tokens                    | incorrect, 1.39s, 2724/237 tokens | incorrect, 2.71s, 5946/358 tokens                                        |
| 10  | aggregation   | podaj wszystkie albumy do których autor nawiązuje w "ostatni?" | incorrect, 1.03s, 34/138 tokens                    | incorrect, 1.03s, 1884/101 tokens | partially correct, 4.18s, 15570/579 tokens                               |

### Notes

In question 7, for tool mode, the tools returned nothing (i.e regex = 0 results). The model made stuff up to answer the question. Perhaps a better system prompt would have solved the issue.

### Screenshots of beautiful human-made chat

![ruda](static/ruda.png)

![oops](static/oops.png)
