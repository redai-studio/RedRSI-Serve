import asyncio
import json
import threading
import unittest

from redrsi_serve.async_benchmark import run_requests


class AsyncBenchmarkTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrency_and_chunked_responses_without_client_thread_growth(self):
        async def handle(reader,writer):
            header=await reader.readuntil(b'\r\n\r\n')
            size=int(next(l.split(b':',1)[1] for l in header.split(b'\r\n') if l.lower().startswith(b'content-length:')))
            request=json.loads(await reader.readexactly(size))
            await asyncio.sleep(.02)
            body=json.dumps({'meta_info':{'completion_tokens':request['sampling_params']['max_new_tokens']}}).encode()
            writer.write(b'HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n'+hex(len(body))[2:].encode()+b'\r\n'+body+b'\r\n0\r\n\r\n')
            await writer.drain();writer.close();await writer.wait_closed()
        server=await asyncio.start_server(handle,'127.0.0.1',0)
        before=threading.active_count()
        async with server:
            rows,elapsed,meta=await run_requests([[1,2]]*96,48,32,server.sockets[0].getsockname()[1],'sglang')
        self.assertEqual(len(rows),96)
        self.assertTrue(all(row[0]==32 and row[2] for row in rows))
        self.assertEqual(meta['peak_inflight'],48)
        self.assertEqual(threading.active_count(),before)
        self.assertGreater(elapsed,0)

    async def test_incomplete_output_is_an_error_not_successful_throughput(self):
        async def handle(reader,writer):
            await reader.readuntil(b'\r\n\r\n')
            body=b'{"usage":{"completion_tokens":3}}'
            writer.write(b'HTTP/1.1 200 OK\r\nContent-Length: '+str(len(body)).encode()+b'\r\nConnection: close\r\n\r\n'+body)
            await writer.drain();writer.close();await writer.wait_closed()
        server=await asyncio.start_server(handle,'127.0.0.1',0)
        async with server:
            rows,_,meta=await run_requests([[1]],1,32,server.sockets[0].getsockname()[1],'vllm','model')
        self.assertFalse(rows[0][2])
        self.assertEqual(meta['error_types'],{'incomplete_output':1})
        self.assertIsNone(meta['prefix_cache']['hit_rate'])

    async def test_prefix_cache_telemetry_coverage_and_token_weighted_hit_rate(self):
        calls=0
        async def handle_sglang(reader,writer):
            nonlocal calls
            await reader.readuntil(b'\r\n\r\n')
            calls+=1
            cached=60 if calls==1 else 0
            body=json.dumps({'meta_info':{'completion_tokens':8,'prompt_tokens':100,'cached_tokens':cached}}).encode()
            writer.write(b'HTTP/1.1 200 OK\r\nContent-Length: '+str(len(body)).encode()+b'\r\nConnection: close\r\n\r\n'+body)
            await writer.drain();writer.close();await writer.wait_closed()
        server=await asyncio.start_server(handle_sglang,'127.0.0.1',0)
        async with server:
            _,_,meta=await run_requests([[1,2],[3,4]],1,8,server.sockets[0].getsockname()[1],'sglang')
        self.assertEqual(meta['prefix_cache'],{'reported_requests':2,'prompt_tokens':200,'cached_tokens':60,'hit_rate':0.3})

        async def handle_vllm(reader,writer):
            await reader.readuntil(b'\r\n\r\n')
            body=json.dumps({'usage':{'completion_tokens':4,'prompt_tokens':80,'prompt_tokens_details':{'cached_tokens':0}}}).encode()
            writer.write(b'HTTP/1.1 200 OK\r\nContent-Length: '+str(len(body)).encode()+b'\r\nConnection: close\r\n\r\n'+body)
            await writer.drain();writer.close();await writer.wait_closed()
        server2=await asyncio.start_server(handle_vllm,'127.0.0.1',0)
        async with server2:
            _,_,meta2=await run_requests([[1,2]],1,4,server2.sockets[0].getsockname()[1],'vllm','model')
        self.assertEqual(meta2['prefix_cache'],{'reported_requests':1,'prompt_tokens':80,'cached_tokens':0,'hit_rate':0.0})


if __name__=='__main__':unittest.main()
