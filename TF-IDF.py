import math
docs=[
    "data science is the future of technology",
    "machine learning is a branch of artificial intelligence",
    "deep learning advances artificial intelligence and data science"
]
query="data science artificial intelligence"

def tokenize(text):
    return text.lower().split()

def compute_tf(doc):
    tf={}
    words=tokenize(doc)
    for word in words:
        tf[word]=tf.get(word, 0) + 1
    return tf

def compute_idf(docs):
    N=len(docs)
    idf={}
    all_words=set(word for doc in docs for word in tokenize(doc))
    for word in all_words:
        count=sum(1 for doc in docs if word in tokenize(doc))
        idf[word]=math.log(N/(1+count))+1
    return idf

def compute_tfidf(tf, idf):
    tfidf={}
    for word, val in tf.items():
        tfidf[word]=val*idf.get(word, 0)
    return tfidf

def cosine_similarity(vec1, vec2):
    dot=sum(vec1.get(w, 0) * vec2.get(w, 0) for w in set(vec1.keys()).union(vec2.keys()))
    norm1=math.sqrt(sum(v*v for v in vec1.values()))
    norm2=math.sqrt(sum(v*v for v in vec2.values()))
    if norm1==0 or norm2==0:
        return 0
    return dot/(norm1*norm2)

idf=compute_idf(docs)

doc_vectors=[]
for d in docs:
    tf=compute_tf(d)
    tfidf=compute_tfidf(tf, idf)
    doc_vectors.append(tfidf)

query_tf=compute_tf(query)
query_vec=compute_tfidf(query_tf, idf)

scores=[]
for i, vec in enumerate(doc_vectors):
    sim=cosine_similarity(query_vec, vec)
    scores.append((i+1, sim))  

scores.sort(key=lambda x: x[1], reverse=True)

print("Query:", query)
print("\nDocument Ranking using Cosine Similarity (TF-IDF + VSM):")
for rank, (doc_id, score) in enumerate(scores, start=1):
    print(f"Rank {rank}: Doc{doc_id}: {docs[doc_id-1]} --> Score = {score:.4f}")

best_doc=scores[0]
print("\nThe document that best matches the query is:")
print(f"Doc{best_doc[0]}: {docs[best_doc[0]-1]} (Score = {best_doc[1]:.4f})")
