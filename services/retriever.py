from services.embeddings import embedding_model


def retrieve(query, index, chunks, top_k=8):

    query_embedding = embedding_model.encode(
        [query]
    ).astype("float32")


    distances, indices = index.search(
        query_embedding,
        top_k
    )


    results = []


    for score, idx in zip(distances[0], indices[0]):

        if idx != -1 and idx < len(chunks):

            chunk = chunks[idx].copy()

            chunk["score"] = float(score)

            results.append(chunk)


    return results