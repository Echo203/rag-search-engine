import json
import math
from collections import Counter, OrderedDict
from typing import TypedDict
from pickle import dump, load
from pathlib import Path
from helpers.preprocess_query import preprocess_query

from const import BM25_K1, BM25_B

# class index(TypedDict):
#     id: int
#     title: str
#     description: str


class InvertedIndex:
    def __init__(self):
        # ID to set of tokens
        self.index = {}

        # ID to full mov object
        self.docmap = {}

        # ID to Object.Counter
        self.term_frequencies = {}

        # ID to int (length of document)
        self.doc_lengths = {}

        self.total_docs = 0

        # TODO: move cache paths here
        # self.doc_lengths_path = os.path.join(CACHE_DIR, "doc_lengths.pkl")

    def __add_document(self, doc_id, text):
        # Tokenize text
        tokenized_text = preprocess_query(text)

        # Assing length to id
        self.doc_lengths[doc_id] = len(tokenized_text)

        # Assing ids to tokens in self.index
        # Update counter in self.term_frequencies
        self.term_frequencies[doc_id] = Counter()
        for token in tokenized_text:
            if token in self.index.keys():
                self.index[token].add(doc_id)
            else:
                self.index[token] = set([doc_id])

            self.term_frequencies[doc_id][token] += 1

    def get_documents(self, term: str):
        query = term.lower()

        results = self.index[query]
        results = sorted(results).copy()

        return results

    def get_tf(self, doc_id, term):
        tokenized_q = preprocess_query(term)
        if len(tokenized_q) != 1:
            raise Exception("Only one word allowed")
        return self.term_frequencies[int(doc_id)][tokenized_q[0]]

    def get_bm25_idf(self, term: str) -> float:
        token = preprocess_query(term)
        if len(token) != 1:
            raise Exception("Only one word allowed")
        df = len(self.index[token[0]])
        return math.log((self.total_docs - df + 0.5) / (df + 0.5) + 1)

    def get_bm25_tf(self, doc_id, term, k1=BM25_K1, b=BM25_B):
        tf = self.get_tf(doc_id, term)
        avg_length = self.__get_avg_doc_length()
        length_norm = 1 - b + b * (self.doc_lengths[doc_id] / avg_length)
        bm25_score = (tf * (k1 + 1)) / (tf + k1 * length_norm)
        return bm25_score

    def bm25(self, doc_id: str, term: str):
        return self.get_bm25_tf(doc_id, term) * self.get_bm25_idf(term)

    def bm25_search(self, query, limit):
        tokenized_q = preprocess_query(query)
        scores = {}
        for index in self.docmap.keys():
            total_bm25_score = 0
            for token in tokenized_q:
                total_bm25_score += self.bm25(index, token)

            scores[index] = total_bm25_score
        # Sort the diciotnary by bm25 score dsc
        sorted_ids = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        results = OrderedDict()
        for i in range(limit):
            id, score = sorted_ids[i]
            results[id] = score
        return results

    def __get_avg_doc_length(self) -> float:
        length_total = 0.0
        for length in self.doc_lengths.values():
            length_total += length
        avg_length = length_total / self.total_docs
        return avg_length

    def build(self):
        file_pointer = open("./data/movies.json")
        db = json.load(file_pointer)
        movies = db["movies"]

        for movie in movies:
            self.__add_document(movie["id"], f"{movie['title']} {movie['description']}")
            self.docmap[movie["id"]] = movie

    def save(self):
        cache_path = Path("cache")
        if not cache_path.exists():
            cache_path.mkdir()
        with open("cache/index.pkl", "wb") as file:
            dump(self.index, file)
        with open("cache/docmap.pkl", "wb") as file:
            dump(self.docmap, file)
        with open("cache/term_frequencies.pkl", "wb") as file:
            dump(self.term_frequencies, file)
        with open(("cache/doc_lengths.pkl"), "wb") as file:
            dump(self.doc_lengths, file)

    def load(self):
        cache_index_path = Path("cache/index.pkl")
        cache_docmap_path = Path("cache/docmap.pkl")
        cache_tf_path = Path("cache/term_frequencies.pkl")
        cache_doc_length_path = Path("cache/doc_lengths.pkl")

        if (
            not cache_docmap_path.exists()
            or not cache_index_path.exists()
            or not cache_tf_path.exists()
            or not cache_doc_length_path.exists()
        ):
            raise Exception("Files do not exist")

        with open(cache_index_path, "rb") as file:
            self.index = load(file)
        with open(cache_docmap_path, "rb") as file:
            self.docmap = load(file)
            self.total_docs = len(self.docmap.keys())
        with open(cache_tf_path, "rb") as file:
            self.term_frequencies = load(file)
        with open(cache_doc_length_path, "rb") as file:
            self.doc_lengths = load(file)
