from fastapi import FastAPI
from wine_pairing import wine_pair_main

# FastAPI() 객체 생성
app = FastAPI()

@app.get("/")
async def home(image_url:str):
    # 사용자 image url을 받음
    print(image_url)
    # 이미지의 요리명, 요리의 풍미 설명(llm)-> wine top-5 검색 -> 요리에 어울리는 와인 추천
    # 1단계 결과: 이미지의 요리명, 요리의 풍미 설명(llm)
    # img_url = 'https://thumbnail.coupangcdn.com/thumbnails/remote/492x492ex/image/vendor_inventory/9d0d/fd3f0d77757f64b2eba0905dcdd85051932ec1ab5e6afc0c3246f403fabc.jpg'
    result = wine_pair_main(image_url)
    print(result)
    # res="llm을 통해 추천 받은 것을 사용자에게 반환"
    return {'message': result}