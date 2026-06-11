from moviepy.editor import VideoFileClip
clip = VideoFileClip("static/restored_video.mp4")
clip.write_videofile("static/output_video.avi", codec="libxvid")

