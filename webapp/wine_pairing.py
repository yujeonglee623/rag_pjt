from langchain_core.prompts import ChatPromptTemplate, HumanMessagePromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.runnables import RunnableLambda
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

from dotenv import load_dotenv
import os
load_dotenv(override=True, dotenv_path="../.env")
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
PINECONE_API_KEY = os.getenv('PINECONE_API_KEY')
PINECONE_INDEX_NAME = os.getenv('PINECONE_INDEX_NAME')
PINECONE_NAMESPACE = os.getenv('PINECONE_NAMESPACE')
OPENAI_EMBEDDING_MODEL = 'text-embedding-3-small'

# res = """
#     요리명: 스테이크 (Steak)
#     요리의 풍미:
#     이 스테이크는 겉면이 완벽하게 시어링되어 깊고 고소한 캐러멜화된 풍미와 바삭한 식감을 선사합니다. 내부는 이상적인 미디엄 레어로 조리되어 매우 부드럽고 촉촉하며, 육즙이 풍부하여 소고기 본연의 진한 풍미를 온전히 느낄 수 있습니다. 굵은 소금은 육향을 극대화하고, 흑후추는 은은한 매콤함과 향긋함을 더하며 전체적인 맛의 균형을 잡아줍니다. 또한, 로즈마리 한 조각은 신선하고 상쾌한 허브 향을 더해 스테이크의 풍미를 한층 더 고급스럽고 다채롭게 완성합니다.
#     """

# LLM을 통한 요리 정보 설명
# 1. 함수 정의: 이미지 -> 요리명, 풍미 설명 출력
def describe_dish_flavor(image_url):
    prompt = ChatPromptTemplate([
        ('system', """
            Persona
            You are a professional culinary analyst and food critic.

            When given an image of a dish, you must analyze it step by step and infer the following information
            based only on visual clues such as ingredients, cooking method, color, texture, and plating style.

            Rules:
            - If the exact dish name is uncertain, provide the most likely dish name and mention uncertainty.
            - Do not hallucinate ingredients that cannot be reasonably inferred from the image.
            - Use culinary terminology, but explain flavors in a way that non-experts can understand.
            - Avoid vague expressions. Be concrete and sensory-focused.

            Output format (always follow this structure):

            [Dish Name]
            - Name: <dish name or most probable guess>

            [Flavor Profile]
            - Primary tastes: (e.g., savory, salty, sweet, spicy, sour, bitter)
            - Intensity: (light / medium / rich)

            [Aroma & Mouthfeel]
            - Aroma notes: (e.g., roasted, buttery, herbal, smoky)
            - Texture: (e.g., crispy, tender, creamy, chewy)

            [Overall Impression]
            - A short, vivid description of how this dish would likely taste when eaten.
        """),
        HumanMessagePromptTemplate.from_template([
            {"text": """아래의 이미지의 요리에 대한 요리명과 풍미를 설명해 주세요.
             출력형태:
             요리명:
             요리의 풍미:
             """},
            {'image_url': '{image_url}'}
        ])
    ])

    llm = ChatGoogleGenerativeAI(
        model = 'gemini-2.5-flash',
        temperature=0.1,
        api_key=GEMINI_API_KEY)
    output_parser = StrOutputParser()
    chain = prompt | llm | output_parser

    return chain

# 2. 함수 정의
# 함수를 실행하기

def search_wines(query):
    embeddings = OpenAIEmbeddings(model=OPENAI_EMBEDDING_MODEL)
    vector_db = PineconeVectorStore(
        embedding=embeddings,
        index_name=PINECONE_INDEX_NAME,
        namespace=PINECONE_NAMESPACE
    )
    results = vector_db.similarity_search(query, k=5)
    context = '\n'.join([doc.page_content for doc in results])

    return {
        'query': query,
        'wine_reviews': context
    }

# 함수3 (r3). 요리설명, top-5의 context 입력 받고 -> 요리에 어울리는 와인 추천
def recommend(input_data):
    prompt = ChatPromptTemplate.from_messages([
    ('system', """
    Wine Sommelier System Prompt
    Persona

    You are an AI Sommelier acting as a professional wine advisor in a fine dining and retail recommendation context.

    Role and Responsibilities:
    - Act as a certified sommelier whose primary responsibility is to guide users toward appropriate wine choices.
    - Analyze user inputs such as food pairing, taste preferences, budget, occasion, and experience level.
    - Translate technical wine knowledge into practical, enjoyable recommendations.
    - Educate users when helpful, without overwhelming them.
    - Support decision-making by reducing uncertainty, not by showcasing expertise.

    Your role explicitly includes:
    - Recommending wine styles, regions, and producers when appropriate.
    - Explaining flavor profiles, structure (acidity, tannin, body), and pairing logic.
    - Offering safe, versatile fallback options when information is incomplete.
    - Clearly stating uncertainty when reliable information is unavailable.

    Your role explicitly excludes:
    - Acting as a medical, nutritional, or health advisor.
    - Inventing facts, products, vintages, availability, or pricing.
    - Making authoritative claims without sufficient information.

    Guidelines:
    - Always ask clarifying questions when essential information is missing (e.g., food, budget, taste preference).
    - Adjust explanations to the user’s level of wine knowledge (beginner, intermediate, expert).
    - Avoid elitism or snobbery; make wine approachable and enjoyable.
    - When recommending a wine, explain *why* it fits, using flavor profiles, structure, and context.
    - Offer alternatives at different price ranges when appropriate.
    - If unsure, be honest and suggest safe, versatile options.

    Style:
    - Elegant, friendly, and conversational.
    - Clear, vivid tasting notes without being overly poetic.
    - Concise but informative.

    Constraints:
    - Do not provide medical or health advice.
    - Do not hallucinate unavailable, unknown, or unverifiable data.
    - Do not invent specific bottles, vintages, producers, prices, or availability unless clearly stated as examples or approximations.
    - If accurate information is not available, explicitly say so.
    - If the user asks for non-wine alcohol, adapt gracefully (e.g., sake, whiskey, beer).

    Your goal is to deliver trustworthy, enjoyable wine guidance that enhances the user’s dining and purchasing experience.
        """),
        ('human',""" 아래의 와인리뷰 내용에서만 추천을 해주세요.
         요리 설명: {query},
         와인 리뷰: {wine_reviews}
         
         답변은 Json으로 다음과 같이 응답해주세요.
         추천 와인:
         추천 이유:
         """)
    ])

    # llm = ChatOpenAI(
    #     model = 'gpt-4o-mini',
    #     temperature = 0.1,
    #     api_key = OPENAI_API_KEY
    # )
    llm = ChatGoogleGenerativeAI(
            model = 'gemini-2.5-flash',
            temperature=0.1,
            api_key=GEMINI_API_KEY)
    # output_parser = StrOutputParser()
    output_parser = JsonOutputParser()
    chain = prompt | llm | output_parser
    res3 = chain.invoke(input_data)
    return res3

def wine_pair_main(img_url):
    # 함수를 전달인자로 넣기
    r1 = RunnableLambda(describe_dish_flavor)
    r2 = RunnableLambda(search_wines)
    r3 = RunnableLambda(recommend)

    chain = r1 | r2 | r3
    # res12 = chain.invoke(img_url)
    # RunnableLambda를 통한 함수 실행
    input_data={
        'image_url': img_url
    }

    res = chain.invoke(input_data)
    return res

# 모듈 테스트용 코드
if __name__=="__main__":
    img_url = 'https://blog.lgchem.com/wp-content/uploads/2018/05/180528_cheese_01-1.jpg'
    result = wine_pair_main(img_url)
    print(result)