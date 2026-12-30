

def combine_chunks(text_chunks, table_chunks):

    # Combine normal text and table chunks
    all_documents = text_chunks + table_chunks

    print("Normal text chunks:", len(text_chunks))
    print("Table chunks:", len(table_chunks))
    print("Total combined chunks:", len(all_documents))

    return all_documents