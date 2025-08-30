import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from starlette.staticfiles import StaticFiles

from schemas import AddressAlignmentRequest

from web.service import predict_one

app = FastAPI()

app.mount('/static', StaticFiles(directory='../../templates'), name='static')


@app.get('/')
async def homepage():
    return FileResponse('../../templates/index.html')


@app.post('/address_alignment')
async def handle_message(message: AddressAlignmentRequest):
    print('-' * 100)
    user_message = message.message
    response = predict_one(user_message)
    print(f'检验{response}')
    return response


if __name__ == '__main__':
    uvicorn.run('app:app', host='0.0.0.0', port=8889, reload=True, reload_dirs=['../../templates'], workers=1)
