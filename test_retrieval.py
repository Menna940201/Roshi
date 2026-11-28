from model import qa_bot

qa = qa_bot()

response = qa.invoke({
    "query": "What is diabetes?"
})

print("\nANSWER:")
print(response["result"])

print("\nSOURCES:")
for doc in response["source_documents"]:
    print(doc.metadata)
    print(doc.page_content[:300])
    print("-" * 50)