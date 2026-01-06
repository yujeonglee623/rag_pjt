from langchain_core.prompts import ChatPromptTemplate, HumanMessagePromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.runnables import RunnableLambda

from dotenv import load_dotenv
import os
load_dotenv(override=True, dotenv_path="../.env")
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')

# LLM을 통한 요리 정보 설명
# 함수 정의: 이미지 -> 요리명, 풍미 설명 출력
def describe_dish_flavor(query):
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

# 함수를 실행하기
def wine_pair_main(img_url):
    # 함수를 전달인자로 넣기
    r1 = RunnableLambda(describe_dish_flavor)

    # RunnableLambda를 통한 함수 실행
    input_data={
        'image_url': img_url
    }
    res = r1.invoke(input_data)
    return res

# 모듈 테스트용 코드
if __name__=="__main__":
    img_url = 'https://thumbnail.coupangcdn.com/thumbnails/remote/492x492ex/image/vendor_inventory/9d0d/fd3f0d77757f64b2eba0905dcdd85051932ec1ab5e6afc0c3246f403fabc.jpg'
    result = wine_pair_main(img_url)
    print(result)