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
    # result = '입안 가득 퍼지는 고소한 육즙과 바삭한 시어링 겉면의 완벽한 조화가 일품인 요리입니다. 갓 구워낸 스테이크의 풍부한 육향에 로즈마리의 은은한 허브향이 더해져 향긋하며, 굵은 바다 소금의 짭짤함과 톡 쏘는 후추가 고기의 깊은 맛을 더욱 끌어올려줍니다. 촉촉하고 부드러운 살코기는 입안에서 녹아내리듯 부드러운 식감을 선사할 것입니다.'
    print(result)
    # res="llm을 통해 추천 받은 것을 사용자에게 반환"
    return {'message': result}

@app.post('/read')
async def read():
    # 비즈니스 로직처리
    return {'message': 'Welcome'}

if __name__=="__main__":
    import uvicorn
    uvicorn.run("main:app", host='localhost', port=8000, reload=True)