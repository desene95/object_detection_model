from utils import read_video, save_video
from trackers import Tracker

def main():
  #Read video
  video_frames =  read_video('/content/object_detection_model/input_video/che_v_ars_3.mp4')
  
  # Initialize tracker
  tracker = Tracker('/content/sample_data/models/best.pt')

  tracks = tracker.get_object_tracks(video_frames, read_from_stub=True, stub_path='/content/object_detection_model/stubs/track_stubs.pkl')

  # Draw output 
  ## Draw object Tracks
  output_video_frames = tracker.draw_annotations(video_frames, tracks)

  # save video
  save_video(output_video_frames, '/content/sample_data/output_video/output_video.avi')

if __name__ == '__main__':
  main()