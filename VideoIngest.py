import cv2
import sys

def play_local_webcam(mirror=True):
    """
    Opens the default local webcam using OpenCV's native backend.
    
    Args:
        mirror (bool): If True, horizontally flips the frame (selfie mode).
    """
    print("Attempting to open default webcam (Index 0)...")
    
    # Try DirectShow first (most reliable on Windows, avoids MSMF errors)
    print("Trying DirectShow backend...")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    
    if not cap.isOpened():
        print("DirectShow failed. Trying FFmpeg backend...")
        cap = cv2.VideoCapture(0, cv2.CAP_FFMPEG)
        
        if not cap.isOpened():
            print("Error: Could not open webcam with any backend.")
            print("Check webcam connection and permissions.")
            return

    print("Webcam opened successfully. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Can't receive frame. Exiting ...")
            break

        if mirror:
            frame = cv2.flip(frame, 1)

        cv2.imshow('Local Webcam', frame)

        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

def play_external_stream(stream_url):
    """
    Streams video from an external source using OpenCV's FFmpeg backend.
    
    Args:
        stream_url (str): The URL of the stream (e.g., 'rtsp://192.168.1.1:554/live', 
                          'udp://@0.0.0.0:11111'). Can also be a file path.
    """
    print(f"Attempting to connect to stream: {stream_url}")
    
    # Use FFmpeg backend explicitly to avoid GStreamer
    cap = cv2.VideoCapture(stream_url, cv2.CAP_FFMPEG)

    if not cap.isOpened():
        print(f"Error: Could not open stream {stream_url}")
        print("Check if the device is streaming and the URL is correct.")
        print("\nTroubleshooting tips:")
        print("- Verify the stream URL format")
        print("- Check network connectivity to the device")
        print("- Ensure the device is actively streaming")
        return

    print(f"Stream {stream_url} opened. Press 'q' to quit.")

    # Reduce buffer size to minimize latency for live streams
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Stream ended or failed to grab frame.")
            break

        cv2.imshow('External Stream', frame)

        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    print("=== Video Ingest Tool (Pure OpenCV) ===")
    print("Select mode:")
    print("1. Play Local Webcam")
    print("2. Play External Stream (e.g., DJI/GoPro RTSP/UDP)")
    print()
    
    if len(sys.argv) > 1:
        mode = sys.argv[1]
    else:
        print("No arguments provided. Defaulting to Local Webcam.")
        print("(Pass 'stream <url>' as arguments to test external stream)")
        print("Example: python VideoIngest.py stream udp://@0.0.0.0:11111")
        print()
        mode = "1"

    if mode == "1" or mode.lower() == "webcam":
        play_local_webcam()
    elif mode == "2" or mode.lower() == "stream":
        if len(sys.argv) > 2:
            url = sys.argv[2]
            play_external_stream(url)
        else:
            print("Error: Please provide a stream URL as the second argument.")
            print("Example: python VideoIngest.py stream udp://@0.0.0.0:11111")
            print("Example: python VideoIngest.py stream rtsp://192.168.1.1:554/live")
    else:
        print("Invalid mode selected. Use '1' or 'webcam' or '2' or 'stream'.")