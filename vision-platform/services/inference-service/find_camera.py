import urllib.request
import re

url = "http://www.insecam.org/en/bytag/Traffic/?page=1"
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
try:
    html = urllib.request.urlopen(req).read().decode('utf-8')
    m3 = re.findall(r'http://[0-9\.]+:\d+/mjpg/video.mjpg|http://[0-9\.]+:\d+/axis-cgi/mjpg/video.cgi', html)
    for cam in set(m3):
        print("Found:", cam)
except Exception as e:
    print("Error:", e)
