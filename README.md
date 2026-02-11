# Search Engine with RAG

## Usage
### Search
Allows you to search for a given term in collections
```sh
uv run main.py search <your-query>
```
### Build
Build all internal hashtables:
- self.index <- Object mapping tokens (preprocessed words) to movie ids
- self.docmap <- Object mapping movie ids to full movie objects
- self.term_frequencies <- (TF) Object mapping movie ids to Counter Objects, that holds count for every instance of a token
```sh
uv run main.py build
```
### TF (Term Frequency)
Allows to check term frequency in a given movie ID
```sh
uv run main.py tf <id> <term>
```
### IDF (Inverse Document Frequency)
Allows you to check inverted frequency of a given term in entire database
(Lower score means the word is more common across whole dataset)
```sh
uv run main.py idf <term>
```
### TF-IDF
Allows you to check TF-IDF score for a given term in given movie id
It's calculated using simple formula:
`TF-IDF = TF * IDF`
Where:
- Frequent words in document get high TF score
- Rare words across entire database get high IDF score
- Result: Best matches are the ones with both high density of a keyword and high rarity 
```sh
uv run main.py tfidf <id> <term>
```