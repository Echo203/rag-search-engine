import json
from typing import TypedDict
from pickle import dump, load
from pathlib import Path
from helpers.preprocess_query import preprocess_query

# class index(TypedDict):
#     id: int
#     title: str
#     description: str


class InvertedIndex:
    def __init__(self):
        self.index = {}
        self.docmap = {}

    def __add_document(self, doc_id, text):
        tokenized_text = preprocess_query(text)
        for token in tokenized_text:
            if token in self.index.keys():
                self.index[token].add(doc_id)
            else:
                self.index[token] = set([doc_id])

    def get_documents(self, term: str):
        query = term.lower()

        results = self.index[query]
        results = sorted(results).copy()

        return results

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

    def load(self):
        cache_index_path = Path("cache/index.pkl")
        cache_docmap_path = Path("cache/docmap.pkl")

        if not cache_docmap_path.exists() or not cache_index_path.exists():
            raise Exception("Files do not exist")

        with open(cache_index_path, "rb") as file:
            self.index = load(file)
        with open(cache_docmap_path, "rb") as file:
            self.docmap = load(file)
