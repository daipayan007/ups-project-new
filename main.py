from agentic import ask_agent

def main():
    print("CSV Chatbot (offline)")
    print("Type 'exit' to quit\n")

    while True:
        user_input = input("You: ")

        if user_input.lower() == "exit":
            print("Exiting chatbot...")
            break

        answer = ask_agent(user_input)
        print("\nBot:", answer, "\n")


if __name__ == "__main__":
    main()
